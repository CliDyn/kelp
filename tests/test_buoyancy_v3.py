"""Buoyancy with a settling law (``modules.buoyancy.law``): ``w_sink`` computed every step from the
particle's size, shape and density and the temperature and salinity of the water around it.

Configuration and refusals, declaration, the eighteen kernels against an independent NumPy
transcription of the published equations (``tests/_seawater_reference.py``), invalid samples and
the two counters, units and conventions, the release checks, the capability rows, a particle that
finds its neutral depth on a continuous profile, and the identity of the module without ``law``.
The module's laws themselves are tested in ``tests/test_seawater_laws.py``.

Each test names in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp.api import (BackwardPolicy, FieldRequirement, KernelSpec, PropertySpec, RunSubsteps,
                      seawater)
from kelp.core.config import load_config
from kelp.engine import preflight as pre
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.modules import buoyancy as bu
from tests import _column_mesh as cm
from tests import _seawater_reference as ref

SPHERE = ("a", "b", "c", "rho_p")
#: the parameters of each law, written out
PARAMETERS = {
    "stokes": SPHERE, "cheng1997": SPHERE, "cheng2009": SPHERE, "zhiyao2008": SPHERE,
    "dietrich1982": SPHERE + ("powers",),
    "francalanci2021": SPHERE,
    "maggi2013": SPHERE + ("l_p", "delta_f", "gamma_f"),
    "waldschlager2019_symmetric": SPHERE + ("is_fibre", "powers"),
    "waldschlager2019_original": SPHERE + ("is_fibre", "powers"),
}
LAWS = tuple(PARAMETERS)
VALUES = {"a": 2e-3, "b": 1.5e-3, "c": 1e-3, "rho_p": 1380.0, "powers": 3.5, "l_p": 1e-6,
          "delta_f": 2.5, "gamma_f": -0.01, "is_fibre": 0.0}
UNITS = {"a": "m", "b": "m", "c": "m", "l_p": "m", "rho_p": "kg m-3"}
FIELDS = {"temp_var": "thetao", "salt_var": "so"}
FIXED = {"fixed_water": {"temp": 10.0, "salt": 35.0}}
CLAMP = {"surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}
UNITS_VALID = ("valid: K, kelvin, Kelvin, degC, deg_C, degree_C, degree_Celsius, degrees_Celsius, "
               "celsius, Celsius, C")


@pytest.fixture(autouse=True)
def generated(tmp_path_factory, monkeypatch):
    """Drivers built in-process go into a folder of the test's own."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def _particle(law, **changes):
    """Every parameter of ``law`` as a constant; a change is another constant, a tuple
    ``("column", k)`` (a seed column) or None (the parameter left out)."""
    out = {}
    for p in PARAMETERS[law]:
        v = changes.pop(p, VALUES[p])
        if isinstance(v, tuple):
            out[p] = {"source": "seed_column", "column": v[1]}
        elif v is not None:
            out[p] = {"source": "constant", "value": v}
    assert not changes, changes
    return out


def _section(law="stokes", water=FIELDS, particle=None, **settings):
    return {"law": law, **water, "particle": particle or _particle(law), **CLAMP, **settings}


def _load(tmp_path, section, *, three_d=True, mesh_type="fesom2", time_dir=1.0, convention=None,
          numerics=None):
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": time_dir},
           "mesh": {"type": mesh_type}, "numerics": {"integrator": "euler", **(numerics or {})},
           "data": {} if convention is None else {"ts_convention": convention}, "time": {},
           "modules": {"buoyancy": section}}
    path = Path(tmp_path) / "config.yaml"
    path.write_text(yaml.safe_dump(doc))
    return load_config(str(path))


def _preflight(tmp_path, section, *, n=0, columns=None, offset=0, units="degC", convention=None):
    """``(module, Preflight, UserWarning texts)``: the module's own preflight of a 3-D z-level run
    (10 layers of 5 m) with ``n`` particles, whose seed column ``k`` is ``columns[k]``."""
    cfg = _load(tmp_path, section, convention=convention)
    m = registry.resolve_config(cfg).modules[0]
    ctx = pre.build_context(
        cfg, cm.column_mesh(np.arange(0.0, 51.0, 5.0)), dt=600.0, time_dir=1.0,
        integrator="euler", time_units="seconds since 2000-01-01", calendar="standard",
        t_first=0.0, t_last=6000.0, n_particles=0, particle_offset=offset, release_step=None,
        seed_path=None, first_record=None, primary_units={"thetao": units, "so": "psu"})
    ctx = dataclasses.replace(ctx, _field_units=pre._bind_field_units(m, ctx), n_particles=n,
                              release_step=np.zeros(n, np.int64),
                              **({} if columns is None else
                                 {"_seed_column": lambda k: np.asarray(columns[k], float)}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = m.module.preflight(ctx)
    return m.module, got, [str(w.message) for w in caught if w.category is UserWarning]


def _refusal(tmp_path, section, **kw):
    with pytest.raises(ValueError) as exc:
        _preflight(tmp_path, section, **kw)
    return str(exc.value)


def _fields_args(law, temp, salt, z, p, *, temp_ok=1.0, salt_ok=1.0, dt=600.0, layer_dz=10.0,
                 teos=0.0, offset=0.0, fraction=0.5, counts=(0, 0)):
    return (temp, temp_ok, salt, salt_ok, z, dt, layer_dz, *(p[q] for q in PARAMETERS[law]), teos,
            offset, fraction, *counts)


# ---------------------------------------------------------------------------
# 1. the configuration
# ---------------------------------------------------------------------------

def test_v3_configuration(tmp_path):
    """The fibre example parses; the canonical configuration, in its order, parses to itself with
    either water; ``powers`` left out for a fibre is not in it.

    Mutant: ``const.powers = 6`` written into the canonical configuration -> red."""
    particle = {"a": {"source": "constant", "value": 2.0e-3},
                "b": {"source": "constant", "value": 1.0e-4},
                "c": {"source": "seed_column", "column": 7},
                "rho_p": {"source": "constant", "value": 1380},
                "is_fibre": {"source": "constant", "value": 1}}
    raw = {"particle": particle, "salt_var": "salt", "temp_var": "temp",
           "law": "waldschlager2019_symmetric", "surface_outcome": "clamp_alive",
           "bed_outcome": "to_settled"}
    m = registry.resolve_config(_load(tmp_path, raw)).modules[0]
    want = {"law": "waldschlager2019_symmetric", "particle": particle, "temp_var": "temp",
            "salt_var": "salt", "surface_outcome": "clamp_alive", "bed_outcome": "to_settled",
            "guard": {"layer_fraction": 0.5}}
    assert m.config == want and list(m.module.canonical_config()) == list(want)
    assert (m.name, m.version, m.module_id) == ("buoyancy", "1", 32)
    for law in LAWS:
        for water in (FIELDS, {"fixed_water": {"temp": -1, "salt": 0}}):
            canonical = bu.Buoyancy.parse_config(
                _section(law, water, guard={"layer_fraction": 0.25}, seed=3)).canonical_config()
            assert bu.Buoyancy.parse_config(canonical).canonical_config() == canonical
            assert list(canonical["particle"]) == list(PARAMETERS[law])
            assert canonical["seed"] == 3 and canonical["guard"] == {"layer_fraction": 0.25}
            assert ("fixed_water" in canonical) == ("temp_var" not in canonical) == (
                water is not FIELDS)
    # a null key is an absent one
    assert bu.Buoyancy.parse_config(
        _section(w_sink=None, reentrain=None, fixed_water=None)).canonical_config() == (
            bu.Buoyancy.parse_config(_section()).canonical_config())
    assert dict(bu.LAW_PARAMETERS) == PARAMETERS and bu.LAWS == LAWS


_W = {"source": "constant", "value": 1e-3}
_ONE_WATER = ("give temp_var and salt_var (the run's temperature and salinity), or fixed_water; "
              "valid: one of the two")
_LAW_LIST = ("stokes, cheng1997, cheng2009, zhiyao2008, dietrich1982, francalanci2021, maggi2013, "
             "waldschlager2019_symmetric, waldschlager2019_original")


def _without(key, **kw):
    section = _section(**kw)
    del section[key]
    return section


REFUSALS = {
    "w_sink_and_law": (_section(w_sink=_W),
                       "w_sink and law are two ways to set the settling velocity; valid: w_sink "
                       "(a value per particle) or law (from the particle and the water)"),
    "reentrain": (_section(surface_outcome="to_surfaced",
                           reentrain={"tau": 3600.0, "depth": [2.0, 3.0]}),
                  "reentrain: not available with law (no re-entry from the surface for a settling "
                  "law); valid: leave reentrain out, or w_sink"),
    "unknown_law": ({**_section(), "law": "cheng"}, f"law: 'cheng'; valid: {_LAW_LIST}"),
    "law_not_a_name": ({**_section(), "law": 3}, f"law: 3; valid: {_LAW_LIST}"),
    "both_waters": (_section(water={**FIELDS, **FIXED}), _ONE_WATER),
    "no_water": (_section(water={}), _ONE_WATER),
    "temp_only": (_section(water={"temp_var": "t"}), _ONE_WATER),
    "salt_and_fixed": (_section(water={"salt_var": "s", **FIXED}), _ONE_WATER),
    "empty_name": (_section(water={**FIELDS, "salt_var": ""}),
                   "salt_var: ''; valid: the name of a variable of the run's output"),
    "negative_salt": (_section(water={"fixed_water": {"temp": 10.0, "salt": -0.1}}),
                      "fixed_water.salt: -0.1; valid: a finite number >= 0"),
    "nan_salt": (_section(water={"fixed_water": {"temp": 10.0, "salt": math.nan}}),
                 "fixed_water.salt: nan; valid: a finite number >= 0"),
    "infinite_temp": (_section(water={"fixed_water": {"temp": math.inf, "salt": 1.0}}),
                      "fixed_water.temp: inf; valid: a finite number"),
    "salt_not_a_number": (_section(water={"fixed_water": {"temp": 10.0, "salt": True}}),
                          "fixed_water.salt: True; valid: a finite number >= 0"),
    "fixed_without_salt": (_section(water={"fixed_water": {"temp": 10.0}}),
                           "fixed_water.salt is required; valid: temp, salt"),
    "fixed_extra": (_section(water={"fixed_water": {"temp": 1.0, "salt": 1.0, "p": 0.0}}),
                    "fixed_water: unknown key p; valid: temp, salt"),
    "no_particle": (_without("particle"),
                    "particle: None; valid: a mapping with a, b, c, rho_p"),
    "missing_parameter": (_section("dietrich1982", particle=_particle("dietrich1982", powers=None)),
                          "particle.powers is required with law dietrich1982; valid: a, b, c, "
                          "rho_p, powers"),
    "extra_parameter": (_section(particle=_particle("dietrich1982")),
                        "particle (stokes): unknown key powers; valid: a, b, c, rho_p"),
    "powers_of_a_fragment": (
        _section("waldschlager2019_original",
                 particle=_particle("waldschlager2019_original", powers=None)),
        "particle.powers is required with law waldschlager2019_original; valid: a, b, c, rho_p, "
        "is_fibre, powers"),
    "powers_of_a_column": (
        _section("waldschlager2019_symmetric",
                 particle=_particle("waldschlager2019_symmetric", powers=None,
                                    is_fibre=("column", 7))),
        "particle.powers is required with law waldschlager2019_symmetric; valid: a, b, c, rho_p, "
        "is_fibre, powers"),
    "drawn_parameter": (_section(particle={**_particle("stokes"),
                                           "a": {"source": "uniform", "low": 0.0, "high": 1.0}}),
                        "particle.a.source: 'uniform'; valid: constant, seed_column"),
    "low_column": (_section(particle=_particle("stokes", c=("column", 6))),
                   "particle.c.column: 6; valid: an integer >= 7 (columns 1-6 are the seed file's "
                   "own)"),
    "nan_parameter": (_section(particle=_particle("stokes", rho_p=math.nan)),
                      "particle.rho_p.value: nan; valid: a finite number"),
    "source_missing": (_section(particle={**_particle("stokes"), "a": {"value": 1.0}}),
                       "particle.a.source is required; valid: constant, seed_column"),
    "water_without_law": ({"w_sink": _W, **CLAMP, "temp_var": "temp"},
                          f"temp_var: needs a settling law; valid: law with one of {_LAW_LIST}, or "
                          "leave temp_var out"),
    "particle_without_law": ({"w_sink": _W, **CLAMP, "particle": _particle("stokes")},
                             f"particle: needs a settling law; valid: law with one of {_LAW_LIST}, "
                             "or leave particle out"),
    "no_outcome": (_without("bed_outcome"),
                   "bed_outcome is required; valid: clamp_alive, to_settled, to_retired"),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_v3_refusals(name, tmp_path):
    """Each unusable section is refused when the config is loaded, with its whole text.

    Mutants: ``w_sink`` ignored beside ``law`` -> red; an extra parameter ignored -> red."""
    section, text = REFUSALS[name]
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, section)
    assert str(exc.value).endswith(f"modules.buoyancy: {text}"), str(exc.value)


# ---------------------------------------------------------------------------
# 2. the declaration
# ---------------------------------------------------------------------------

#: the kernel inputs that are not a parameter of the particle, by the name of the argument
_INPUT_OF = {"temp": "field.temp", "temp_ok": "field_ok.temp", "salt": "field.salt",
             "salt_ok": "field_ok.salt", "z": "z", "dt": "dt", "layer_dz": "layer_dz",
             "teos10": "const.teos10", "temp_offset": "const.temp_offset",
             "layer_fraction": "const.layer_fraction", "n_invalid": "buoyancy_invalid_ts_steps",
             "n_cross": "buoyancy_layer_cross_steps", "fixed_temp": "const.fixed_temp",
             "fixed_salt": "const.fixed_salt"}


@pytest.mark.parametrize("fixed", [False, True], ids=["fields", "fixed_water"])
@pytest.mark.parametrize("law", LAWS)
def test_v3_declaration(law, fixed, tmp_path):
    """Properties, field requirements and kernels of each law, all parameters constants and all
    from seed columns: every argument of the settling kernel is bound to the input of its own
    name; with ``fixed_water`` no counter, no field and no ``layer_dz``.

    Mutants: ``b`` and ``c`` exchanged in the inputs -> red; counters declared with
    ``fixed_water`` -> red; the kernel run for ``SURFACED`` particles too -> red."""
    water = FIXED if fixed else FIELDS
    params = PARAMETERS[law]
    columns = {p: 7 + i for i, p in enumerate(params)}
    for keyed in ({}, columns):
        section = _section(law, water, _particle(law, **{p: ("column", k)
                                                         for p, k in keyed.items()}))
        m = registry.resolve_config(_load(tmp_path, section)).modules[0]
        want = [PropertySpec("w_sink", "float64", initial=0.0, units="m s-1",
                             long_name="settling velocity, positive down")]
        want += [PropertySpec(f"buoyancy_{p}", "float64", initial=0.0, to_write=False,
                              units=UNITS.get(p, "1")) for p in keyed]
        if not fixed:
            want += [PropertySpec("buoyancy_invalid_ts_steps", "int32", initial=0,
                                  scope="trajectory", units="1", long_name="steps with an invalid "
                                  "temperature or salinity sample (w_sink set to 0)"),
                     PropertySpec("buoyancy_layer_cross_steps", "int32", initial=0,
                                  scope="trajectory", units="1", long_name="steps with "
                                  "|w_sink|·dt above layer_fraction times the layer thickness")]
        assert m.module.properties() == tuple(want)
        assert sorted(p.name for p in m.properties) == sorted(p.name for p in want)
        assert m.module.required_fields() == (() if fixed else (
            FieldRequirement("primary", "temp", "passive_step", source_var="thetao"),
            FieldRequirement("primary", "salt", "passive_step", source_var="so")))
        *init, settle, term = m.kernels
        assert init == [KernelSpec("init_particles", bu.init_w_column, (f"seed_column_{k}",),
                                   (f"buoyancy_{p}",)) for p, k in keyed.items()]
        assert term == KernelSpec("vertical_velocity", bu.w_term, ("w_sink", "time_dir"), ("dw",))
        fn = getattr(bu, f"settle_{law}_fixed" if fixed else f"settle_{law}")
        arguments = list(inspect.signature(fn).parameters)
        inputs = tuple(_INPUT_OF.get(a) or (f"buoyancy_{a}" if a in keyed else f"const.{a}")
                       for a in arguments)
        outputs = ("w_sink",) if fixed else ("w_sink", "buoyancy_invalid_ts_steps",
                                             "buoyancy_layer_cross_steps")
        assert settle == KernelSpec("update_state", fn, inputs, outputs, statuses=("ALIVE",))
        head = ["fixed_temp", "fixed_salt", "z"] if fixed else [
            "temp", "temp_ok", "salt", "salt_ok", "z", "dt", "layer_dz"]
        tail = ["teos10"] if fixed else ["teos10", "temp_offset", "layer_fraction", "n_invalid",
                                         "n_cross"]
        assert arguments == head + list(params) + tail
        assert m.optional["capability_name"] == "buoyancy/v3"
        assert m.optional["reads_ts_convention"] is True
        assert dict(m.rng_streams) == {} and m.optional["proposals"] == ()


def test_v3_backward(tmp_path):
    """Backward with ``clamp_alive`` at both ends only, as without a law.

    Mutant: ``backward_policy`` FREEZE_STATE with a law -> red."""
    m = registry.resolve_config(_load(tmp_path, _section(), time_dir=-1.0)).modules[0]
    assert m.backward is BackwardPolicy.ALLOW
    settled = _section(bed_outcome="to_settled")
    assert registry.resolve_config(_load(tmp_path, settled)).modules[0].backward is (
        BackwardPolicy.REFUSE)
    with pytest.raises(ValueError, match="to_settled"):
        _load(tmp_path, settled, time_dir=-1.0)


# ---------------------------------------------------------------------------
# 3.-5. the kernels
# ---------------------------------------------------------------------------

def _random_inputs(n, seed):
    """Particles inside the release checks and waters over the whole range, 5 % of the samples
    unusable in each of three ways together, kelvin and Celsius, both conventions."""
    rng = np.random.default_rng(seed)
    a = np.exp(rng.uniform(math.log(1e-5), math.log(5e-3), n))
    b = a * rng.uniform(0.5, 1.0, n)
    c = np.minimum(np.maximum(b * rng.uniform(0.3, 1.0, n), 0.21 * np.sqrt(a * b)), b)
    p = {"a": a, "b": b, "c": c, "rho_p": rng.uniform(900.0, 2650.0, n),
         "powers": rng.uniform(1.0, 6.0, n), "is_fibre": rng.integers(0, 2, n).astype(float),
         "l_p": np.minimum(rng.uniform(0.1, 1.0, n) * 1e-6, 0.5 * c),
         "delta_f": rng.uniform(2.2, 3.0, n), "gamma_f": rng.uniform(-0.02, 0.0, n)}
    w = {"theta": rng.uniform(-2.5, 40.0, n), "salt": rng.uniform(0.0, 42.0, n),
         "z": rng.uniform(0.0, 6000.0, n), "teos": rng.integers(0, 2, n).astype(float),
         "offset": rng.choice([0.0, 273.15], n), "temp_ok": np.ones(n), "salt_ok": np.ones(n),
         "dt": rng.uniform(60.0, 7200.0, n), "layer_dz": np.exp(rng.uniform(-7.0, 4.6, n)),
         "fraction": rng.uniform(0.05, 1.0, n)}
    w["temp"] = w["theta"] + w["offset"]
    kind = rng.choice(4, n, p=[0.95, 0.02, 0.015, 0.015])
    w["temp"][kind == 1], w["temp_ok"][kind == 1] = 0.0, 0.0
    w["salt"][kind == 2], w["salt_ok"][kind == 2] = 0.0, 0.0
    w["salt"][kind == 3] = -1.0
    return p, w, kind == 0


def _oracle(law, p, temp, salt, z, teos):
    """``w_sink`` of the reference: the state of the water, the excess density, the law."""
    q = {**p, "Lp": p["l_p"]}
    out = np.empty(z.size)
    for flag, convention in ((0.0, "eos80"), (1.0, "teos10")):
        m = teos == flag
        _, _, rho_w, _, nu = ref.seawater_state(temp[m], salt[m], z[m], convention)
        out[m] = ref.w_sink(law, {k: v[m] for k, v in q.items()},
                            ref.excess_density(p["rho_p"][m], rho_w), nu)
    return out


def _harness(name, compiled):
    """``run(x, n0, n1, out)``: the kernel ``name`` on the rows of ``x``, its counters last."""
    fn = getattr(bu, name)
    names = list(inspect.signature(fn).parameters)
    args = [{"n_invalid": "n0[i]", "n_cross": "n1[i]"}.get(a, f"x[i, {j}]")
            for j, a in enumerate(names)]
    one = "out[i, 0]" if name.endswith("_fixed") else "out[i, 0], out[i, 1], out[i, 2]"
    scope = {"buoyancy": bu}
    exec(f"def run(x, n0, n1, out):\n    for i in range(len(x)):\n"
         f"        {one} = buoyancy.{name}({', '.join(args)})\n", scope)
    if not compiled:
        return names, lambda x, n0, n1, out: scope["run"](
            _Rows(x.tolist()), n0.tolist(), n1.tolist(), out)
    from numba import njit
    from kelp.backends.numba.ops_numba import register_physics_modules
    register_physics_modules(("kelp.api.seawater", "kelp.modules.buoyancy"))
    return names, njit(scope["run"])


class _Rows(list):
    """Rows of Python floats read as ``x[i, j]``."""
    def __getitem__(self, ij):
        return list.__getitem__(self, ij[0])[ij[1]]


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "compiled"])
@pytest.mark.parametrize("law", LAWS)
def test_wrappers_match_the_oracle(law, compiled):
    """2 000 particles and waters: ``w_sink`` of both kernels of the law equals the NumPy
    reference within 1e-12, 0 where the sample is unusable; the counters equal their definition.

    Mutants: ``b`` handed over for ``c`` in one kernel -> red; the kelvin offset added instead of
    subtracted -> red; the convention not handed on -> red."""
    n = 2000
    p, w, usable = _random_inputs(n, 11)
    columns = {**{k: v for k, v in p.items()}, **w, "teos10": w["teos"],
               "temp_offset": w["offset"], "layer_fraction": w["fraction"],
               "fixed_temp": w["theta"], "fixed_salt": np.abs(w["salt"]),
               "n_invalid": np.zeros(n), "n_cross": np.zeros(n)}
    n0 = np.arange(n, dtype=np.int32) % 7
    n1 = np.arange(n, dtype=np.int32) % 5

    names, run = _harness(f"settle_{law}", compiled)
    out = np.empty((n, 3))
    run(np.column_stack([columns[k] for k in names]), n0, n1, out)
    safe = usable, w["theta"], w["salt"]
    want = np.zeros(n)
    want[usable] = _oracle(law, {k: v[usable] for k, v in p.items()}, w["theta"][usable],
                           w["salt"][usable], w["z"][usable], w["teos"][usable])
    assert 60 < np.count_nonzero(~safe[0]) < 160 and np.all(want[usable] != 0.0)
    np.testing.assert_allclose(out[:, 0], want, rtol=1e-12, atol=0.0)
    crosses = np.abs(out[:, 0]) * w["dt"] > w["fraction"] * w["layer_dz"]
    assert 0.1 < np.mean(crosses) < 0.95
    np.testing.assert_array_equal(out[:, 1], n0 + ~usable)
    np.testing.assert_array_equal(out[:, 2], n1 + crosses)

    names, run = _harness(f"settle_{law}_fixed", compiled)
    out = np.empty((n, 1))
    run(np.column_stack([columns[k] for k in names]), n0, n1, out)
    want = _oracle(law, p, w["theta"], np.abs(w["salt"]), w["z"], w["teos"])
    np.testing.assert_allclose(out[:, 0], want, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("law", LAWS)
def test_invalid_samples(law):
    """Without a usable temperature or salinity, or with a salinity below 0, ``w_sink`` is exactly
    0, one step is counted as invalid and none as crossing the layer, however thin the layer.

    Mutant: the old ``w_sink`` or the velocity in the replacement water kept -> red."""
    kernel = getattr(bu, f"settle_{law}")
    args = dict(dt=3600.0, layer_dz=1e-9, counts=(4, 9))
    w, n0, n1 = kernel(*_fields_args(law, 10.0, 35.0, 100.0, VALUES, **args))
    assert w > 0.0 and (n0, n1) == (4, 10)
    for temp, salt, flags in ((0.0, 35.0, {"temp_ok": 0.0}), (10.0, 0.0, {"salt_ok": 0.0}),
                              (10.0, -1.0, {})):
        w, n0, n1 = kernel(*_fields_args(law, temp, salt, 100.0, VALUES, **flags, **args))
        assert w == 0.0 and (n0, n1) == (5, 9)
    w, n0, n1 = kernel(*_fields_args(law, 10.0, 0.0, 100.0, VALUES, **args))   # fresh water
    assert w > 0.0 and (n0, n1) == (4, 10)


@pytest.mark.parametrize("rho_p", [1380.0, 900.0], ids=["sinks", "rises"])
def test_layer_counter_strict(rho_p):
    """A step of exactly ``layer_fraction`` of the layer is not counted, the next smaller layer
    is, for a sinking and a rising particle.

    Mutants: ``>=`` -> red; the signed velocity compared -> red (rising)."""
    p = {**VALUES, "rho_p": rho_p}
    w, _, _ = bu.settle_stokes(*_fields_args("stokes", 10.0, 35.0, 100.0, p, dt=600.0))
    assert (w > 0.0) == (rho_p > 1030.0)
    x = abs(w) * 600.0
    for layer_dz, added in ((2.0 * x, 0), (2.0 * x * (1.0 - 2.0 ** -52), 1)):
        got = bu.settle_stokes(*_fields_args("stokes", 10.0, 35.0, 100.0, p, dt=600.0,
                                             layer_dz=layer_dz, counts=(2, 3)))
        assert got == (w, 2, 3 + added)


# ---------------------------------------------------------------------------
# 6. units and convention
# ---------------------------------------------------------------------------

def test_units_and_convention(tmp_path):
    """The ``units`` attribute of the temperature gives the offset, the run's convention the
    constant ``teos10``; no attribute or another unit is refused; ``fixed_water`` asks for no
    units; the constants of the run are exactly those the kernels read.

    Mutants: the offset fixed at 0 -> red; ``teos10`` always 0 -> red."""
    for units, offset in (("K", 273.15), ("degC", 0.0), ("C", 0.0)):
        module, got, caught = _preflight(tmp_path, _section(), units=units)
        assert got.constants["temp_offset"] == offset and got.constants["teos10"] == 0.0
        assert caught == [] and got.substep_guards == got.outer_guards == ()
        assert got.constants["layer_fraction"] == 0.5
    assert _refusal(tmp_path, _section(), units=None) == (
        f"the temperature variable thetao has no units attribute; {UNITS_VALID}")
    assert _refusal(tmp_path, _section(), units="degF") == (
        f"the temperature variable thetao has units 'degF'; {UNITS_VALID}")
    for water in (FIELDS, FIXED):
        for convention, teos10 in (("eos80", 0.0), ("teos10", 1.0)):
            for law in LAWS:
                module, got, _ = _preflight(tmp_path, _section(law, water), units="K",
                                            convention=convention)
                assert got.constants["teos10"] == teos10
                read = {x[len("const."):] for k in module.kernels() for x in k.inputs
                        if x.startswith("const.")}
                assert set(got.constants) == read
                assert all(got.constants[p] == VALUES[p] for p in PARAMETERS[law])
    _, got, _ = _preflight(tmp_path, _section(water=FIXED), units=None)
    assert (got.constants["fixed_temp"], got.constants["fixed_salt"]) == (10.0, 35.0)


# ---------------------------------------------------------------------------
# 7. the release checks
# ---------------------------------------------------------------------------

AXES_RULE = "a >= b >= c > 0"
CSF_RULE = "c/sqrt(a*b) > 0.2"
FRACTAL_RULE = "1 <= delta_f*((a*b*c)^(1/3)/l_p)^gamma_f <= 3"
#: law, the rule, the values that fail it before any other rule (the others of VALUES)
_AGGREGATE = {"a": 1e-4, "b": 1e-4, "c": 1e-4, "l_p": 1e-6, "delta_f": 1.0, "gamma_f": -0.01}
CHECKS = {
    "a_below_b": ("stokes", AXES_RULE, {"a": 1e-3}),
    "b_below_c": ("francalanci2021", AXES_RULE, {"c": 1.8e-3}),
    "no_thickness": ("cheng2009", AXES_RULE, {"c": 0.0}),
    "density": ("zhiyao2008", "rho_p > 0", {"rho_p": 0.0}),
    "flat_grain": ("dietrich1982", CSF_RULE, {"a": 1e-3, "b": 1e-3, "c": 2e-4}),
    "dietrich_roundness": ("dietrich1982", "0 <= powers <= 6", {"powers": 6.5}),
    "fibre_flag": ("waldschlager2019_original", "is_fibre = 0 or 1", {"is_fibre": 0.5}),
    "no_roundness": ("waldschlager2019_symmetric", "0 < powers <= 6 where is_fibre = 0",
                     {"powers": 0.0}),
    "primary_size": ("maggi2013", "0 < l_p <= (a*b*c)^(1/3)", {"l_p": 1.5e-3}),
    "fractal_range": ("maggi2013", "1 <= delta_f <= 3", {"delta_f": 3.1}),
    "gamma_range": ("maggi2013", "-0.2 <= gamma_f <= 0", {"gamma_f": 0.01}),
    "fractal_dimension": ("maggi2013", FRACTAL_RULE, _AGGREGATE),
    # the other end of the rules with two ends
    "dietrich_roundness_low": ("dietrich1982", "0 <= powers <= 6", {"powers": -0.1}),
    "roundness_high": ("waldschlager2019_symmetric", "0 < powers <= 6 where is_fibre = 0",
                       {"powers": 6.5}),
    "primary_size_low": ("maggi2013", "0 < l_p <= (a*b*c)^(1/3)", {"l_p": 0.0}),
    "fractal_range_low": ("maggi2013", "1 <= delta_f <= 3", {"delta_f": 0.9}),
    "gamma_range_low": ("maggi2013", "-0.2 <= gamma_f <= 0", {"gamma_f": -0.25}),
}
RULE_READS = {AXES_RULE: ("a", "b", "c"), CSF_RULE: ("a", "b", "c"), "rho_p > 0": ("rho_p",),
              "0 <= powers <= 6": ("powers",), "is_fibre = 0 or 1": ("is_fibre",),
              "0 < powers <= 6 where is_fibre = 0": ("is_fibre", "powers"),
              "0 < l_p <= (a*b*c)^(1/3)": ("a", "b", "c", "l_p"),
              "1 <= delta_f <= 3": ("delta_f",), "-0.2 <= gamma_f <= 0": ("gamma_f",),
              FRACTAL_RULE: ("a", "b", "c", "l_p", "delta_f", "gamma_f")}


@pytest.mark.parametrize("name", sorted(CHECKS))
def test_release_checks(name, tmp_path):
    """Each rule failing in the constants, with 1 000 particles and with none (``kelp info``
    without a seed file), and in one particle of 1 000 whose parameters are seed columns: refused
    with the rule, the count, the particle id and its values.  Without particles a rule that reads
    a column has nothing to check.

    Mutants: the constants tiled to no particles -> red; the id without the particle offset ->
    red; the rule of the case left out -> red; one end of a rule with two ends left out -> red."""
    law, rule, bad = CHECKS[name]
    values = {**VALUES, **bad}
    reads = RULE_READS[rule]
    shown = ", ".join(f"{p}={float(values[p])!r}" for p in reads)
    section = _section(law, particle=_particle(law, **{p: values[p] for p in PARAMETERS[law]}))
    for n in (0, 1000):
        assert _refusal(tmp_path, section, n=n, offset=40) == (
            f"particle: {rule} fails for the constant values ({shown}); valid: {rule}")

    good = {**VALUES, **({} if set(bad) != set(_AGGREGATE) else {**_AGGREGATE, "delta_f": 2.0})}
    columns = {}
    for i, p in enumerate(reads):
        columns[7 + i] = np.full(1000, good[p])
        columns[7 + i][517] = values[p]
    keyed = _section(law, particle=_particle(law, **{
        **{p: good[p] for p in PARAMETERS[law]},
        **{p: ("column", 7 + i) for i, p in enumerate(reads)}}))
    assert _refusal(tmp_path, keyed, n=1000, columns=columns, offset=40) == (
        f"particle: {rule} fails for 1 of 1000 particles (the first: particle id 557, {shown}); "
        f"valid: {rule}")
    _, _, caught = _preflight(tmp_path, keyed, n=517, columns={k: v[:517]
                                                               for k, v in columns.items()})
    assert caught == []
    _preflight(tmp_path, keyed, n=0)


def test_release_check_mixes_constants_and_columns(tmp_path):
    """A rule on a constant and a column is checked per particle; the roundness only where the
    particle is no fibre.

    Mutant: the roundness checked for a fibre too -> red."""
    law = "waldschlager2019_symmetric"
    fibres = np.tile([1.0, 0.0], 5)
    section = _section(law, particle=_particle(law, powers=0.0, is_fibre=("column", 9)))
    assert _refusal(tmp_path, section, n=10, columns={9: fibres}) == (
        "particle: 0 < powers <= 6 where is_fibre = 0 fails for 5 of 10 particles (the first: "
        "particle id 1, is_fibre=0.0, powers=0.0); valid: 0 < powers <= 6 where is_fibre = 0")
    _preflight(tmp_path, section, n=10, columns={9: np.ones(10)})


@pytest.mark.parametrize("d", [1e-3, 3e-3, 1e-4, 7.3e-5])
def test_single_grain_aggregate_accepted(d, tmp_path):
    """An aggregate that is one solid grain, ``l_p = a = b = c`` with ``delta_f`` 3: accepted,
    although ``cbrt(d*d*d)`` is one unit in the last place below ``d`` for 1 mm.

    Mutant: the checks without the allowance for round-off -> red at 1 mm and 3 mm."""
    grain = {"a": d, "b": d, "c": d, "l_p": d, "delta_f": 3.0, "gamma_f": -0.2}
    assert np.cbrt(1e-3 * 1e-3 * 1e-3) < 1e-3
    for n in (0, 3):
        _preflight(tmp_path, _section("maggi2013", particle=_particle("maggi2013", **grain)), n=n)


@pytest.mark.parametrize("ulps, delta_f", [(-8, 1.0), (8, 3.0)], ids=["below_1", "above_3"])
def test_fractal_dimension_round_off(ulps, delta_f, tmp_path):
    """An aggregate whose ``l_p`` is its own size but for a few units in the last place, at either
    end of the range of the fractal dimension: accepted, although the dimension comes out below 1
    or above 3 by round-off, as constants and as seed columns.

    Mutant: no allowance for round-off at that end of the range -> red."""
    d = np.array([1e-3, 1e-4])
    l_p = d * (1.0 + ulps * 2.0 ** -52)
    dimension = delta_f * (np.cbrt(d * d * d) / l_p) ** -0.2
    assert ((dimension < 1.0) if delta_f == 1.0 else (dimension > 3.0)).all()
    np.testing.assert_allclose(dimension, delta_f, rtol=1e-15, atol=0.0)
    for size, primary in zip(d.tolist(), l_p.tolist()):
        _preflight(tmp_path, _section("maggi2013", particle=_particle(
            "maggi2013", a=size, b=size, c=size, l_p=primary, delta_f=delta_f, gamma_f=-0.2)))
    axes = {p: ("column", 7) for p in "abc"}
    _preflight(tmp_path, _section("maggi2013", particle=_particle(
        "maggi2013", **axes, l_p=("column", 8), delta_f=delta_f, gamma_f=-0.2)),
        n=2, columns={7: d, 8: l_p})


def test_seed_column_not_finite(tmp_path):
    """A seed column with a value that is not finite is refused with the count and the first
    particle, the roundness of a fibre included, before any rule.

    Mutant: no finiteness check -> red (NaN passes no rule, an infinite roundness passes all)."""
    law = "waldschlager2019_original"
    column = np.full(20, 1e-3)
    column[[3, 9]] = math.nan
    section = _section(law, particle=_particle(law, c=("column", 7)))
    assert _refusal(tmp_path, section, n=20, columns={7: column}, offset=100) == (
        "particle.c: the seed column 7 gives a value that is not finite for 2 of 20 particles "
        "(the first: particle id 103); valid: finite numbers")
    powers = np.full(20, 6.0)
    powers[3] = math.inf
    section = _section(law, particle=_particle(law, is_fibre=1.0, powers=("column", 8)))
    assert _refusal(tmp_path, section, n=20, columns={8: powers}) == (
        "particle.powers: the seed column 8 gives a value that is not finite for 1 of 20 "
        "particles (the first: particle id 3); valid: finite numbers")


def test_flat_particle_warning(tmp_path):
    """``francalanci2021`` warns below a shape factor of 0.068, once: with the count for seed
    columns, with the constant one without particles too; no other law warns.

    Mutant: the constants tiled to no particles -> red."""
    text = ("; the law francalanci2021 can overpredict the speed of such particles by a factor of "
            "two")
    flat = dict(a=1e-3, b=1e-3, c=5e-5)
    for n in (0, 4):
        _, _, caught = _preflight(tmp_path, _section("francalanci2021", particle=_particle(
            "francalanci2021", **flat)), n=n)
        assert caught == ["modules.buoyancy: c/sqrt(a*b) < 0.068 for the constant axes (0.05)"
                          + text]
    keyed = _section("francalanci2021", particle=_particle("francalanci2021", a=1e-3, b=1e-3,
                                                           c=("column", 7)))
    _, _, caught = _preflight(tmp_path, keyed, n=4, columns={7: [5e-5, 1e-3, 6.9e-5, 6e-5]})
    assert caught == ["modules.buoyancy: c/sqrt(a*b) < 0.068 for 2 of 4 particles" + text]
    assert _preflight(tmp_path, keyed, n=0)[2] == []
    assert _preflight(tmp_path, _section(particle=_particle("stokes", **flat)))[2] == []


def test_to_surfaced_needs_the_sea_surface(tmp_path, monkeypatch):
    """A settling law with ``surface_outcome: to_surfaced`` on a mesh whose first interface is at
    5 m is refused, with either water; on a mesh that begins at the surface it is accepted.

    Mutant: the preflight of a settling law run before the check of the surface -> red."""
    whole = cm.column_mesh
    for water in (FIELDS, FIXED):
        section = _section(water=water, surface_outcome="to_surfaced")
        _preflight(tmp_path, section)
        with monkeypatch.context() as m:
            m.setattr(cm, "column_mesh", lambda _levels: whole(np.arange(5.0, 55.0, 5.0)))
            assert _refusal(tmp_path, section) == (
                "surface_outcome: to_surfaced needs the sea surface at the top interface "
                "(z_levels[0] = 0); the mesh's z_levels[0] is 5 m; valid: clamp_alive, or a mesh "
                "whose first interface is 0")


# ---------------------------------------------------------------------------
# 8. the capability rows
# ---------------------------------------------------------------------------

def test_capability(tmp_path):
    """A settling law needs a 3-D z-level run.  The rows of the matrix refuse 2-D and sigma, with
    sampled water (before the layer thickness the kernel reads) as with ``fixed_water``; PCHIP is
    refused where a field is sampled; ``w_sink`` on sigma keeps its row.

    Mutant: a settling law under the capability name ``buoyancy`` -> red (``fixed_water`` passes on
    FESOM-C sigma)."""
    for kw, row in (({"three_d": False}, "row 'buoyancy_v3_2d': buoyancy with a settling law "
                                         "needs a 3-D run (mode.Fdrift3D: true)"),
                    ({"mesh_type": "fesomc"}, "row 'fesomc_sigma': no other module supports "
                                              "sigma coordinates in this version")):
        with pytest.raises(ValueError) as exc:
            _load(tmp_path, _section(), **kw)
        assert str(exc.value).endswith(row), str(exc.value)
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, _section(water=FIXED), three_d=False)
    assert str(exc.value).endswith("row 'buoyancy_v3_2d': buoyancy with a settling law needs a "
                                   "3-D run (mode.Fdrift3D: true)"), str(exc.value)
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, _section(water=FIXED), mesh_type="fesomc")
    assert str(exc.value).endswith("row 'fesomc_sigma': no other module supports sigma "
                                   "coordinates in this version"), str(exc.value)
    pchip = {"temporal_reconstruction": "pchip"}
    with pytest.raises(ValueError) as exc:
        _load(tmp_path, _section(), numerics=pchip)
    assert str(exc.value).endswith(
        "modules.buoyancy: a once-per-step sample of 'thetao' from the run's own output is not "
        "defined with temporal_reconstruction: pchip in this version; valid: linear")
    for water, kw in ((FIXED, {"numerics": pchip}), (FIXED, {}), (FIELDS, {}),
                      (FIELDS, {"mesh_type": "healpix"})):
        m = registry.resolve_config(_load(tmp_path, _section(water=water), **kw)).modules[0]
        assert m.capability.row_id == "default"
    for extra in ({}, {"surface_outcome": "to_surfaced", "bed_outcome": "to_settled",
                       "reentrain": {"tau": 3600.0, "depth": [2.0, 3.0]}}):
        cfg = _load(tmp_path, {"w_sink": _W, **CLAMP, **extra}, mesh_type="fesomc")
        assert registry.resolve_config(cfg).modules[0].capability.row_id == "buoyancy_sigma"


# ---------------------------------------------------------------------------
# 9.-10. single velocities
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant, want", [("symmetric", 5.2110154846626636e-3),
                                           ("original", 8.404744544746424e-3)])
def test_fibre_without_powers(variant, want, tmp_path):
    """A polyester fibre, 5 mm by 0.1 mm, in water of 10 degC and 35 at 100 m: the published
    formula gives ``want``; accepted without ``powers``, whose value no bit depends on.

    Mutant: ``powers`` required for a constant fibre -> red."""
    law = f"waldschlager2019_{variant}"
    fibre = {"a": 5e-3, "b": 1e-4, "c": 1e-4, "rho_p": 1380.0, "is_fibre": 1}
    got = {}
    for powers in (None, 6, 2):
        for water in (FIELDS, FIXED):
            module, pf, _ = _preflight(tmp_path, _section(law, water, _particle(
                law, **fibre, powers=powers)))
            assert pf.constants["powers"] == (6.0 if powers is None else powers)
            p = {k: pf.constants[k] for k in PARAMETERS[law]}
            if water is FIELDS:
                w = getattr(bu, f"settle_{law}")(*_fields_args(law, 10.0, 35.0, 100.0, p))[0]
            else:
                w = getattr(bu, f"settle_{law}_fixed")(
                    pf.constants["fixed_temp"], pf.constants["fixed_salt"], 100.0,
                    *(p[k] for k in PARAMETERS[law]), 0.0)
            got[powers, water is FIELDS] = w
    assert set(got.values()) == {got[None, True]}
    assert got[None, True] == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("convention, want", [("eos80", 8.813558978882364e-5),
                                              ("teos10", 8.868872676969067e-5)])
def test_fixed_water_stokes(convention, want, tmp_path):
    """A 0.1 mm sphere of 1050 kg/m3 in water of 10 degC and 35 at 100 m sinks with Stokes'
    velocity at the density and viscosity of that water, in either convention.

    Mutant: the convention not handed to the ``fixed_water`` kernel -> red (teos10)."""
    sphere = dict(a=1e-4, b=1e-4, c=1e-4, rho_p=1050.0)
    _, pf, _ = _preflight(tmp_path, _section(water=FIXED, particle=_particle("stokes", **sphere)),
                          convention=convention)
    k = pf.constants
    w = bu.settle_stokes_fixed(k["fixed_temp"], k["fixed_salt"], 100.0,
                               *(k[p] for p in SPHERE), k["teos10"])
    rho_w, nu = seawater.state(10.0, 35.0, 100.0, k["teos10"])
    assert w == pytest.approx(want, rel=1e-12)
    assert w == pytest.approx((1050.0 - rho_w) / rho_w * 9.81 * 1e-8 / (18.0 * nu), rel=1e-12)


# ---------------------------------------------------------------------------
# 11. a near-neutral particle on a continuous profile
# ---------------------------------------------------------------------------

#: where water of the profile below has 1028 kg/m3 (bisection on the reference density), m
Z_NEUTRAL = 173.15805592684796


def _step(law, z, d, dt, time_dir):
    """One step of the column scheme: ``w_sink`` at the step-start depth, then the move."""
    theta = 2.0 + 16.0 * math.exp(-z / 150.0)
    salt = 34.6 + 0.4 * (1.0 - math.exp(-z / 400.0))
    p = {"a": d, "b": d, "c": d, "rho_p": 1028.0, "is_fibre": 0.0, "powers": 6.0}
    w = getattr(bu, f"settle_{law}")(*_fields_args(law, theta, salt, z, p, dt=dt))[0]
    return min(max(z + time_dir * w * dt, 0.0), 2000.0), w


@pytest.mark.parametrize("law, dt", [("stokes", 1800.0), ("waldschlager2019_symmetric", 10800.0),
                                     ("cheng1997", 10800.0)])
def test_continuous_column(law, dt):
    """A 1 mm sphere of 1028 kg/m3 in a stratified column of 2000 m, released at five depths,
    reaches the depth of its own density within 120 days, from above and from below; near it the
    distance decays at the rate of linear theory (Stokes).

    Mutants: the pressure left out of the density -> red; the sign of ``delta`` reversed -> red."""
    ends = []
    for z0 in (5.0, 60.0, 400.0, 1200.0, 1990.0):
        z, path = z0, []
        for k in range(int(round(120 * 86400 / dt))):
            z, w = _step(law, z, 1e-3, dt, 1.0)
            if k == 0:
                assert (w > 0.0) == (z0 < Z_NEUTRAL)
            path.append(z - Z_NEUTRAL)
        ends.append(z)
        if law == "stokes" and z0 == 5.0:
            r = np.array(path)
            near = (np.abs(r[:-1]) < 0.1) & (np.abs(r[:-1]) > 1e-6)
            rate = (1.0 - np.median(r[1:][near] / r[:-1][near])) / dt
            assert rate == pytest.approx(3.53904291044998e-6, rel=0.01)
    np.testing.assert_allclose(ends, Z_NEUTRAL, rtol=0.0, atol=6e-8)


def test_continuous_round_trip():
    """A 3 mm sphere released 0.5 m above its neutral depth, 50 hourly steps forward and 50 back:
    half of the distance is left, ``(1 - (lambda dt)^2)^50`` in linear theory, since each step
    uses the water of its own start.

    Mutant: the pressure left out of the density -> red."""
    z = Z_NEUTRAL - 0.5
    for direction in (1.0, -1.0):
        for _ in range(50):
            z, _w = _step("stokes", z, 3e-3, 3600.0, direction)
    ratio = (z - Z_NEUTRAL) / -0.5
    assert ratio == pytest.approx(0.5153850996872507, rel=1e-8)
    assert ratio == pytest.approx(0.5159409042743072, rel=0.01)


# ---------------------------------------------------------------------------
# 12. without a law
# ---------------------------------------------------------------------------

#: the libraries the fingerprints below were computed with (Python, Numba, llvmlite, NumPy)
VERSIONS = ("3.13.13 | packaged by conda-forge | (main, Apr  8 2026, 02:00:33) [GCC 14.3.0]",
            "0.65.1", "0.47.0", "2.4.6")
_COLUMN = ("7d7253b2d84b845132c88dc00baa70db", "50dfd2dce19a9574e43858a8d05f4d19")
_POST = ("9eede48e6206a8434d43e2e8648fa4ee", "ed46bd876525879bdffca4af56be0604")
#: per source of w_sink: its section, the parameters attribute, and of the init driver the
#: SHA-256 of the text (32 digits) and the fingerprint, all as before the settling laws
WITHOUT_LAW = {
    "constant": ({"value": 1e-3}, (1e-3,),
                 ("cb276004f6d4e2b622ab11c80a3f0c8b", "655edcbc4a2017046e97a8e93c162789")),
    "seed_column": ({"column": 7}, (7.0,),
                    ("8131792de612dae3c4bac83a6690c1f1", "b7471612b9b2ca368d224bef4a0bec2c")),
    "uniform": ({"low": 0.0, "high": 1e-3}, (0.0, 1e-3),
                ("9b35aabd246c8644a7add8db28636713", "431cadb6201efa157e696db5a0744ff2")),
    "normal": ({"mean": 0.0, "sd": 1e-3}, (0.0, 1e-3),
               ("2618700d1530614857f5b7c858a2caed", "130023f4d3282fc0dc5bfce5316ba02a")),
    "lognormal": ({"median": 1e-3, "sigma_ln": 0.5}, (1e-3, 0.5),
                  ("d69bfdd7c1decc35a5b9b07ee1559edd", "55c16ee79dfc69517c0e560c94318953")),
}
_V1_CASES = [(s, o, False) for s in WITHOUT_LAW
             for o in (("clamp_alive", "clamp_alive"), ("to_surfaced", "to_retired"))]
_V1_CASES.append(("constant", ("to_surfaced", "to_retired"), True))


@pytest.mark.parametrize("source, outcomes, reentrain", _V1_CASES)
def test_v1_v2_identity(source, outcomes, reentrain, tmp_path, monkeypatch):
    """The module without ``law`` is what it was: the canonical configuration, the property, no
    field, the capability rows, the attributes, and the text and fingerprint of every driver.
    The fingerprints are compared without the root ``rint``, which came later and is in every one.

    Mutants: a statement added to ``w_term`` -> red (the fingerprint); ``law: null`` written into
    the canonical configuration -> red."""
    import llvmlite
    import numba

    from kelp.backends.numba.driver_gen import bind_kernel
    params, attribute, init = WITHOUT_LAW[source]
    raw = {"w_sink": {"source": source, **params}, "surface_outcome": outcomes[0],
           "bed_outcome": outcomes[1]}
    want = {**raw, "guard": {"layer_fraction": 0.5}}
    if reentrain:
        raw["reentrain"] = {"tau": 3600.0, "depth": [2.0, 3.2]}
        want["reentrain"] = raw["reentrain"]
    for mesh_type, row in (("fesom2", "default"), ("fesomc", "buoyancy_sigma")):
        m = registry.resolve_config(_load(tmp_path, raw, mesh_type=mesh_type)).modules[0]
        assert m.capability.row_id == row
    assert m.config == want and list(m.module.canonical_config()) == list(want)
    assert (m.name, m.version, m.module_id) == ("buoyancy", "1", 32)
    assert m.properties == (PropertySpec("w_sink", "float64", initial=0.0, units="m s-1",
                                         long_name="settling velocity, positive down"),)
    assert m.module.required_fields() == ()
    assert m.optional["capability_name"] == "buoyancy"
    assert m.optional["reads_ts_convention"] is False
    assert registry.reads_ts_convention_config(_load(tmp_path, raw)) is False

    module, pf, _ = _preflight(tmp_path, raw, n=2, columns={7: [1e-3, 2e-3]})
    assert pf.notes == ()
    attrs = {"buoyancy_surface_outcome": outcomes[0], "buoyancy_bed_outcome": outcomes[1],
             "buoyancy_w_sink_source": source, "buoyancy_w_sink_params": attribute}
    if reentrain:
        attrs.update(buoyancy_reentrain_tau_s=3600.0, buoyancy_reentrain_depth_m=(2.0, 3.2))
    attrs.update(buoyancy_n_sub=2, buoyancy_dt_sub_s=300.0, buoyancy_guard_layer_fraction=0.5,
                 buoyancy_dz_min_m=5.0)
    got = module.attributes(pf, RunSubsteps(n_sub=2, dt_sub=300.0))
    assert got == attrs and list(got) == list(attrs)

    from kelp.backends.numba import ops_numba
    roots = ops_numba.fingerprint_roots
    monkeypatch.setattr(ops_numba, "fingerprint_roots", lambda: tuple(
        fn for fn in roots() if fn is not ops_numba._OVERLOADS["rint"]))
    versions = (sys.version, numba.__version__, llvmlite.__version__, np.__version__)
    pinned = {"init_particles": ("init", init), "vertical_velocity": ("column", _COLUMN)}
    if reentrain:
        pinned["post_step"] = ("post", _POST)
    assert {k.hook for k in m.kernels} == set(pinned)
    for hook, (kind, (text, fingerprint)) in pinned.items():
        kernels = tuple(bind_kernel(k, m.module_id) for k in m.kernels if k.hook == hook)
        source_text, got_fp, _, _ = pre._render(kernels, hook, kind, m.properties)
        assert hashlib.sha256(source_text.encode()).hexdigest()[:32] == text, kind
        if versions == VERSIONS and not numba.config.DISABLE_JIT:
            assert got_fp == fingerprint, kind


# ---------------------------------------------------------------------------
# 13. the run log, the attributes and the kelp info line
# ---------------------------------------------------------------------------

def test_leg_summary():
    """The totals of the two counters, summed in 64 bits; None where there is no counter.

    Mutant: ``leg_summary`` left out -> red; the sum in the counters' own 32 bits -> red."""
    m = bu.Buoyancy.parse_config(_section())
    line = ("buoyancy: {} particle-steps with an invalid temperature or salinity sample so far "
            "(w_sink 0), {} particle-steps with |w_sink|*dt above 0.5 of the layer so far")

    def arrays(a, b):
        return {"w_sink": np.zeros(3), "buoyancy_invalid_ts_steps": np.array(a, np.int32),
                "buoyancy_layer_cross_steps": np.array(b, np.int32)}
    assert m.leg_summary(arrays([0, 2, 5], [1, 0, 0])) == line.format(7, 1)
    top = 2 ** 31 - 1
    assert m.leg_summary(arrays([top, top, 0], [0, 0, 0])) == line.format(4294967294, 0)
    assert bu.Buoyancy.parse_config(_section(water=FIXED)).leg_summary({"w_sink": [0.0]}) is None
    for extra in ({}, {"surface_outcome": "to_surfaced",
                       "reentrain": {"tau": 3600.0, "depth": [2.0, 3.0]}}):
        v1 = bu.Buoyancy.parse_config({"w_sink": _W, **CLAMP, **extra})
        assert v1.leg_summary({"w_sink": np.zeros(3)}) is None


def test_v3_attributes_and_note(tmp_path):
    """The global attributes in their order and the ``kelp info`` line, with sampled and with fixed
    water; the convention is an attribute only when it is ``teos10``.

    Mutant: ``buoyancy_ts_convention`` written for eos80 too -> red."""
    law = "waldschlager2019_symmetric"
    particle = _particle(law, a=2e-3, b=1e-3, c=("column", 7), rho_p=1380, is_fibre=1, powers=None)
    run = RunSubsteps(n_sub=1, dt_sub=600.0)
    tail = {"buoyancy_n_sub": 1, "buoyancy_dt_sub_s": 600.0, "buoyancy_guard_layer_fraction": 0.5,
            "buoyancy_dz_min_m": 5.0}
    module, pf, _ = _preflight(tmp_path, _section(law, particle=particle), units="C", n=2,
                               columns={7: [1e-4, 2e-4]})
    assert pf.notes == (
        "law: waldschlager2019_symmetric (6 Newton steps); water from thetao [C], so (eos80); "
        "particle: a constant 0.002 m, b constant 0.001 m, c seed column 7 m, rho_p constant "
        "1380.0 kg m-3, is_fibre constant 1.0",)
    want = {"buoyancy_surface_outcome": "clamp_alive", "buoyancy_bed_outcome": "clamp_alive",
            "buoyancy_law": law, "buoyancy_variant": "symmetric",
            "buoyancy_particle_sources": "a=constant 0.002, b=constant 0.001, c=seed column 7, "
                                         "rho_p=constant 1380.0, is_fibre=constant 1.0",
            "buoyancy_temp_offset": 0.0, "buoyancy_pressure": "p[dbar] = z[m]", **tail}
    got = module.attributes(pf, run)
    assert got == want and list(got) == list(want)

    module, pf, _ = _preflight(tmp_path, _section(water=FIXED), convention="teos10")
    assert pf.notes == (
        "law: stokes; water fixed at temp 10 C, salt 35 (teos10); particle: a constant 0.002 m, b "
        "constant 0.0015 m, c constant 0.001 m, rho_p constant 1380.0 kg m-3",)
    want = {"buoyancy_surface_outcome": "clamp_alive", "buoyancy_bed_outcome": "clamp_alive",
            "buoyancy_law": "stokes",
            "buoyancy_particle_sources": "a=constant 0.002, b=constant 0.0015, c=constant 0.001, "
                                         "rho_p=constant 1380.0",
            "buoyancy_temp_offset": 0.0, "buoyancy_pressure": "p[dbar] = z[m]",
            "buoyancy_fixed_water": (10.0, 35.0), "buoyancy_ts_convention": "teos10", **tail}
    got = module.attributes(pf, run)
    assert got == want and list(got) == list(want)
    _, pf, _ = _preflight(tmp_path, _section(), units="K")
    assert module.attributes(pf, run)["buoyancy_temp_offset"] == 273.15
