"""The oil of a record while it weathers: its density and viscosity in the present water, the water
content of the emulsion, the pour point, and what they do to the entrainment.

The numbers of the emulsion come from the exact solution of ``dY/dt = K (U + 1)**2 (1 - Y/Y_max)``
and from Mooney (1951), both in De Dominicis et al. (2013, Eqs. B14, B15); those of the weathering
run from an implementation of the published formulas apart from the kernels; whole tables are
compared with ``tests/_oil_reference.py``.  The oil is invented (``tests/_oil_records.py``).

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

import kelp.modules.oil as oil_mod
from kelp.modules.oil import Oil
from tests import _oil_records as rec
from tests import _oil_reference as ref
from tests.test_oil_config import (AS_GIVEN, BARE, CAVEAT, COLUMN, DEEP, FLAT, JONSWAP, RUN, check,
                                   section)
from tests.test_oil_kernels import OUTPUTS as OUTPUTS_V1
from tests.test_oil_kernels import _inputs, _wanted

ALIVE, SURFACED = 1.0, 6.0
STATE = ("oil_y", "oil_rho", "oil_mu")
WRAPPERS = {"oil_stage2_v2_surface": OUTPUTS_V1[:7] + STATE,
            "oil_stage2_v2_column": OUTPUTS_V1 + STATE}
#: the fits, the tension, the onset, the pour point and the distilled mass of the invented crude
MEDIUM = dict(rho_a=1082.40772, rho_b=-0.684008529, nu_a=2.67116408e-13, nu_k=5498.71537,
              sigma_ow=0.0235, y_max=0.9, f_bull=0.184754024, pour_c=-11.5)
#: a slick of that oil with usable samples, every process on, from the waves
DEFAULTS = dict(
    dt=600.0, status=SURFACED, z=0.0, temp=10.0, temp_ok=1.0, salt=35.0, salt_ok=1.0, u10=10.0,
    v10=0.0, u10_ok=1.0, v10_ok=1.0, hs=2.0, hs_ok=1.0, per=7.0, per_ok=1.0, oil_d=0.0,
    oil_mass=1.0, oil_q0=2.0 ** 24, oil_mass_evap=0.0, oil_f_evap=0.0, oil_y=0.0, oil_rho=885.0,
    oil_mu=0.045, n_ts=0.0, n_wind=0.0, n_light=0.0, n_pour=0.0, teos10=0.0, temp_offset=0.0,
    evap_scheme=1.0, pct_d=18.0, f_max=1.0, p0_bar=0.05, film_m=0.02, entrain=1.0, jonswap=0.0,
    fetch=170000.0, johansen=0.0, wind_used=1.0, q=2.0 ** -24, emulsify=1.0, **MEDIUM)


@pytest.fixture(autouse=True)
def _folder(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def step(name="oil_stage2_v2_column", **changes):
    """The outputs of one call of a kernel, by name."""
    unknown = set(changes) - set(DEFAULTS)
    assert not unknown, unknown
    fn = getattr(oil_mod, name)
    values = {**DEFAULTS, **changes}
    return dict(zip(WRAPPERS[name],
                    fn(*(values[p] for p in inspect.signature(fn).parameters)), strict=True))


def bits(x):
    return np.float64(x).tobytes()


@pytest.fixture(scope="module")
def record_file(tmp_path_factory):
    return rec.write(tmp_path_factory.mktemp("record"))


def with_record(path, shape=DEEP, **kw) -> Oil:
    """The module with the record at ``path`` in a run of ``shape``."""
    raw = section(**{"rho_kgm3": None, "mu_pas": None, "sigma_ow": None, "pct_d": None, **kw})
    return Oil.parse_config({**raw, "record": str(path)}).for_run(shape)


def _update(module):
    (spec,) = [k for k in module.kernels() if k.hook == "update_state"]
    return spec


# ---------------------------------------------------------------------------
# five days of a slick
# ---------------------------------------------------------------------------

#: after ``k`` steps: F, Y; and of step ``k``: rho, mu, the entrainment rate, d50
WEATHERING = (
    (6, 0.112843488, 0.0, 888.730704, 0.0992824319, 0.00212072575, 0.000322117956),
    (36, 0.1616497, 0.0, 888.730704, 0.122703209, 0.00170759696, 0.000343231448),
    (144, 0.199646392, 0.899609999, 1013.07044, 32.1872342, 8.77073932e-05, 0.0048218661),
    (720, 0.243810219, 0.9, 1013.13177, 38.6781151, 7.30567173e-05, 0.00524850315),
)


def test_v2_weathering_order(record_file):
    """The invented crude for five days at 10 degC under 10 m/s with the sea of Carter (1982), dt
    600 s, through the constants of the preflight and the inputs the module declares.  The first
    step already uses the oil at 10 degC (3.298e-3 s-1; the 15 degC values of the release would
    give 4.535e-3); the emulsion starts one step after the fraction has passed its onset; the
    rate falls to 0.02215 of its first value.

    Mutants: the rate from the density and viscosity of the step start -> red (step 0); the water
    content from the new fraction -> red (the onset); the factor ``exp(4 F)`` left out -> red."""
    module = with_record(record_file, **JONSWAP, f_max=1.0)
    spec = _update(module)
    assert spec.function is oil_mod.oil_stage2_v2_column
    constants = check(module).constants
    state = {"dt": 600.0, "status": 6.0, "z": 0.0, "oil_d": 0.0, "oil_mass": 1.0,
             "oil_q0": 2.0 ** 24, "oil_mass_evap": 0.0, "oil_f_evap": 0.0, "oil_y": 0.0,
             "oil_rho": constants["rho15"], "oil_mu": constants["mu15"],
             "oil_n_ts_invalid": 0.0, "oil_n_wind_invalid": 0.0, "oil_n_not_lighter": 0.0,
             "oil_n_below_pour_point": 0.0, "field.temp": 10.0, "field.salt": 35.0,
             "field.u10": 6.0, "field.v10": -8.0,
             **{f"field_ok.{n}": 1.0 for n in ("temp", "salt", "u10", "v10")},
             **{f"const.{n}": v for n, v in constants.items()}}
    rows = []
    for _ in range(720):
        state.update(zip(spec.outputs, spec.function(*(state[n] for n in spec.inputs)),
                         strict=True))
        rows.append([state[n] for n in ("oil_f_evap", "oil_y", "oil_rho", "oil_mu", "oil_q_ent",
                                        "oil_d50")])
    rows = np.array(rows)
    rate = rows[:, 4]
    np.testing.assert_allclose(rate[0], 0.00329828373, rtol=1e-8)
    for k, *want in WEATHERING:
        np.testing.assert_allclose(rows[k - 1], want, rtol=2e-8, err_msg=str(k))
    onset = int(np.argmax(rows[:, 1] > 0.0))
    assert onset + 1 == 85 and rows[onset - 1, 0] >= constants["f_bull"] > rows[onset - 2, 0]
    assert (np.diff(rate) <= 0.0).all() and round(rate[-1] / rate[0], 6) == 0.02215
    assert [state[f"oil_n_{n}"] for n in ("ts_invalid", "wind_invalid", "not_lighter",
                                          "below_pour_point")] == [0.0] * 4


# ---------------------------------------------------------------------------
# the emulsion
# ---------------------------------------------------------------------------

def test_emulsification():
    """The water content after steps of 600 s at 5 m/s with ``y_max = 0.8`` is the exact solution;
    it grows from the onset of the emulsion on, in the slick, with a usable wind and for an oil that
    forms an emulsion; everywhere else it keeps its bits.  The viscosity grows by the factor of
    Mooney: 1 without water, 24.8041 at 0.7.

    Mutants: the gate ``F > f_bull`` -> red; the constant 0.65 of Mooney at 0.6 -> red; the gate
    without the switch -> red; droplets taking up water -> red."""
    y, got = 0.0, {}
    for k in range(1, 721):
        y = step(oil_y=y, oil_f_evap=0.5, u10=3.0, v10=4.0, y_max=0.8, evap_scheme=0.0)["oil_y"]
        exact = 0.8 * -math.expm1(-1.6e-6 * 36.0 * 600.0 * k / 0.8)
        assert abs(y - exact) <= 1e-12
        got[k] = round(y, 8)
    assert [got[k] for k in (6, 36, 144, 720)] == [0.18266506, 0.63108228, 0.79840988, 0.8]

    # the time in which 1/e of the content is still missing: 1 - Y/Y_max = exp(-dt/tau)
    top = 1.0 / 1.333
    for wind, tau, unit in ((0.0, 5.427, 86400.0), (5.0, 3.618, 3600.0), (10.0, 1.076, 3600.0),
                            (20.0, 0.295, 3600.0)):
        y = step(oil_f_evap=0.5, u10=wind, y_max=top, dt=600.0)["oil_y"]
        assert round(-600.0 / math.log1p(-y / top) / unit, 3) == tau

    onset = MEDIUM["f_bull"]
    assert step(oil_y=0.1, oil_f_evap=onset)["oil_y"] > 0.1
    for held in (0.1, -0.0):
        for change in (dict(oil_f_evap=float(np.nextafter(onset, 0.0))), dict(status=ALIVE),
                       dict(y_max=0.0), dict(u10=0.0, u10_ok=0.0), dict(v10=0.0, v10_ok=0.0),
                       dict(emulsify=0.0)):
            got = step(**{"oil_y": held, "oil_f_evap": 0.5, **change})["oil_y"]
            assert bits(got) == bits(held), change

    dry = step(oil_f_evap=0.2)["oil_mu"]
    assert dry == step(oil_f_evap=0.2, y_max=0.0)["oil_mu"]
    assert round(step(oil_f_evap=0.2, oil_y=0.7)["oil_mu"] / dry, 4) == 24.8041
    np.testing.assert_allclose(dry / step()["oil_mu"], math.exp(0.8), rtol=1e-14)


def test_without_emulsification(record_file):
    """``emulsification: false`` beside a wind stream: the wind is still read (for the entrainment)
    and the water content stays 0.  Without a process that needs a wind none is read.

    Mutant: the switch not handed to the kernel -> red."""
    module = with_record(record_file, emulsification=False)
    constants = check(module).constants
    assert (constants["emulsify"], constants["wind_used"]) == (0.0, 1.0)
    assert "field.u10" in _update(module).inputs
    slick = {k: v for k, v in constants.items() if k in DEFAULTS}
    for name in WRAPPERS:
        assert step(name, **{**slick, "oil_f_evap": 0.5})["oil_y"] == 0.0
        assert step(name, **{**slick, "oil_f_evap": 0.5, "emulsify": 1.0})["oil_y"] > 0.0
    bare = _update(with_record(record_file, FLAT, **BARE, emulsification=False))
    assert not {"field.u10", "field.v10"} & set(bare.inputs)


# ---------------------------------------------------------------------------
# samples that are not usable, the pour point
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", WRAPPERS)
def test_v2_invalid_ts_keeps_state(name):
    """Without a usable temperature or salinity the density, the viscosity and the evaporated
    fraction of a slick and of a droplet keep their bits, and the step is counted; with both, the
    density and the viscosity are those of the present water, in a droplet too.  Emulsification
    needs the wind alone: past its onset a slick takes up water all the same.

    Mutants: the density and the viscosity written in spite of it -> red; the emulsification
    gated on the temperature and salinity -> red."""
    held = dict(oil_rho=901.0000000000001, oil_mu=0.12345678901234567, oil_y=0.2,
                oil_f_evap=0.1)
    for status in (ALIVE, SURFACED):
        for lost in (dict(temp=0.0, temp_ok=0.0), dict(salt=0.0, salt_ok=0.0), dict(salt=-1.0)):
            got = step(name, status=status, **held, **lost)
            assert all(bits(got[key]) == bits(held[key]) for key in STATE + ("oil_f_evap",))
            assert (got["n_ts"], got["n_pour"]) == (1.0, 0.0)
            wet = step(name, status=status, **{**held, "oil_f_evap": 0.5}, **lost)["oil_y"]
            if status == SURFACED:
                assert wet > held["oil_y"]
                assert wet == step(name, **{**held, "oil_f_evap": 0.5})["oil_y"]
            else:
                assert bits(wet) == bits(held["oil_y"])
        got = step(name, status=status, **held)
        rho_w = ref.water_state(10.0, 35.0, 0.0, "eos80", 0.0)[2]
        want = ref.oil_state(10.0, 0.1, 0.2, rho_w, *(MEDIUM[k] for k in ("rho_a", "rho_b", "nu_a",
                                                                         "nu_k")))
        np.testing.assert_allclose((got["oil_rho"], got["oil_mu"]), want, rtol=1e-13)
        assert got["n_ts"] == 0.0


@pytest.mark.parametrize("name", WRAPPERS)
def test_v2_other_statuses_keep_density_and_viscosity(name):
    """Only the slick and the droplets take the density and the viscosity of the present water.

    Mutant: written for every status with a usable sample -> red."""
    held = dict(oil_rho=901.0000000000001, oil_mu=0.12345678901234567)
    for status in (0.0, 2.0, 3.0, 5.0):
        got = step(name, status=status, **held)
        assert all(bits(got[key]) == bits(held[key]) for key in held), status


def test_pour_point_counter():
    """Every step of a slick in water colder than its pour point is counted, whatever the unit of
    the temperature; a droplet, a slick at its pour point and one without a usable sample are not.

    Mutants: ``T <= pour_c`` -> red; droplets counted -> red; the temperature compared as the file
    gives it -> red (K)."""
    cold = dict(pour_c=8.5, temp=8.0)
    for name in WRAPPERS:
        n = 0.0
        for _ in range(3):
            n = step(name, n_pour=n, **cold)["n_pour"]
        assert n == 3.0
        assert step(name, pour_c=8.5, temp=281.15, temp_offset=273.15)["n_pour"] == 1.0
        assert step(name, pour_c=8.5, temp=288.15, temp_offset=273.15)["n_pour"] == 0.0
        assert step(name, pour_c=8.0, temp=8.0)["n_pour"] == 0.0
        assert step(name, status=ALIVE, **cold)["n_pour"] == 0.0
        assert step(name, temp_ok=0.0, **cold)["n_pour"] == 0.0


def test_entrainment_and_rise_of_the_weathered_oil():
    """The rate, the droplet diameters, the rise velocity and the count of oil that is not lighter
    use the density and the viscosity of the step.

    Mutant: the rise with the density of the step start -> red."""
    f, y = 0.2, 0.6
    rho_w, nu = ref.water_state(10.0, 35.0, 0.0, "eos80", 0.0)[2:]
    rho, mu = ref.oil_state(10.0, f, y, rho_w, *(MEDIUM[k] for k in ("rho_a", "rho_b", "nu_a",
                                                                    "nu_k")))
    got = step(oil_f_evap=f, oil_y=y)
    want = ref.entrainment_rate(SURFACED, True, rho_w, rho, mu, 0.0235, 2.0, 7.0, 10.0)
    np.testing.assert_allclose([got[k] for k in ("oil_q_ent", "oil_d_o", "oil_d50")], want,
                               rtol=1e-12)
    rise = step(status=ALIVE, oil_f_evap=f, oil_y=y, oil_d=3e-4)["oil_w"]
    np.testing.assert_allclose(rise, ref.w_rise_tkalich(3e-4, rho, rho_w, nu), rtol=1e-12)
    assert step(rho_a=1300.0)["n_light"] == 1.0 and got["n_light"] == 0.0


# ---------------------------------------------------------------------------
# the kernels against the reference
# ---------------------------------------------------------------------------

def _record_inputs(n, seed):
    """The particles of the version without a record, each with a record of its own: densities, fits
    and tensions over their ranges, emulsions from none to nearly the largest water content, half
    of them past the onset, pour points on both sides of the water temperature."""
    x, nan = _inputs(n, seed)
    rng = np.random.default_rng(seed + 1)
    u = rng.uniform
    nu_k = u(20.0, 14000.0, n)
    own = dict(
        rho_b=u(-0.8, 0.0, n), nu_k=nu_k, y_max=rng.choice([0.0, 0.4, 0.9], n),
        nu_a=np.exp(u(math.log(1e-6), math.log(1e-2), n) - nu_k / 288.15),
        f_bull=u(0.0, 0.6, n), pour_c=u(-20.0, 30.0, n),
        emulsify=rng.integers(0, 2, n).astype(float), oil_rho=u(700.0, 1060.0, n),
        oil_mu=np.exp(u(-7.0, 4.0, n)))
    own["rho_a"] = u(700.0, 1040.0, n) - 288.15 * own["rho_b"]
    own["oil_y"] = own["y_max"] * u(0.0, 1.0, n)
    for table in (x, nan):
        table.update(own)
        del table["rho_o"], table["mu_o"]
    return x, nan


def _wanted_v2(x):
    """The outputs from the reference; a sample that is not usable is NaN in ``x``."""
    status = x["status"]
    surf = status == SURFACED
    parts = [ref.water_state(x["temp"], x["salt"], x["z"], conv, x["temp_offset"])
             for conv in ("eos80", "teos10")]
    ts_ok, t, rho_w, _nu = (np.where(x["teos10"] == 1.0, b, a) for a, b in zip(*parts))
    rho, mu = ref.oil_state(t, x["oil_f_evap"], x["oil_y"], rho_w, x["rho_a"], x["rho_b"],
                            x["nu_a"], x["nu_k"])
    rho, mu = np.where(ts_ok, rho, x["oil_rho"]), np.where(ts_ok, mu, x["oil_mu"])
    want, usable = _wanted({**x, "rho_o": rho, "mu_o": mu})
    wind = np.sqrt(x["u10"] ** 2 + x["v10"] ** 2)
    want["n_pour"] = x["n_pour"] + (surf & ts_ok & (t < x["pour_c"]))
    want.update(oil_rho=rho, oil_mu=mu, oil_y=ref.emulsion_water(
        x["oil_y"], x["oil_f_evap"], x["f_bull"], x["y_max"], wind, x["dt"],
        surf & (x["emulsify"] == 1.0)))
    return want, usable


def _table(name, columns, compiled):
    """The outputs of the kernel ``name`` on every row, one column each."""
    fn = getattr(oil_mod, name)
    names = list(inspect.signature(fn).parameters)
    x = np.column_stack([columns[k] for k in names])
    if not compiled:
        return np.array([fn(*row) for row in x.tolist()])
    from numba import njit
    from kelp.backends.numba.ops_numba import register_physics_modules
    register_physics_modules(("kelp.api.seawater", "kelp.modules.oil"))
    n_out = len(WRAPPERS[name])
    scope = {"oil": oil_mod}
    exec("def run(x, out):\n    for i in range(len(x)):\n"
         f"        {', '.join(f'out[i, {j}]' for j in range(n_out))} = oil.{name}("
         f"{', '.join(f'x[i, {j}]' for j in range(len(names)))})\n", scope)
    out = np.empty((len(x), n_out))
    njit(scope["run"])(x, out)
    return out


@pytest.mark.parametrize("compiled", [False, True], ids=["python", "compiled"])
@pytest.mark.parametrize("name", WRAPPERS)
def test_v2_wrappers_against_oracle(name, compiled):
    """5 000 random inputs: every output equals the NumPy reference within 1e-12, and is finite.

    Mutants: two arguments exchanged between a kernel and its helper -> red; an output in another
    place -> red."""
    x, nan = _record_inputs(5000, 33)
    out = _table(name, x, compiled)
    want, usable = _wanted_v2(nan)
    for j, key in enumerate(WRAPPERS[name]):
        rows = usable if key in ("oil_d50", "oil_d_o") else slice(None)
        np.testing.assert_allclose(out[rows, j], want[key][rows], rtol=1e-12, atol=1e-300,
                                   err_msg=key)
        assert np.isfinite(out[:, j]).all(), key
    got = dict(zip(WRAPPERS[name], out.T))
    assert 200 < np.count_nonzero(got["oil_y"] != x["oil_y"]) < 2000
    assert 500 < np.count_nonzero(got["n_pour"] != x["n_pour"]) < 2500


# ---------------------------------------------------------------------------
# the declaration, the constants and the attributes
# ---------------------------------------------------------------------------

def test_v2_declaration(record_file):
    """Every parameter of a kernel is bound to the input of its name, and the kernel writes the
    state of the oil after the outputs it has without a record.

    Mutants: two record constants exchanged -> red; the column kernel in a 2-D run -> red."""
    counters = {"n_ts": "oil_n_ts_invalid", "n_wind": "oil_n_wind_invalid",
                "n_light": "oil_n_not_lighter", "n_pour": "oil_n_below_pour_point"}
    masses = ("oil_mass", "oil_mass_evap", "oil_f_evap") + tuple(counters.values())
    fields = {**{n: f"field.{n}" for n in ("temp", "salt", "u10", "v10")},
              **{f"{n}_ok": f"field_ok.{n}" for n in ("temp", "salt", "u10", "v10")}}
    seas = {DEEP: {"hs": "field.hs", "hs_ok": "field_ok.hs", "per": "field.tp",
                   "per_ok": "field_ok.tp"},
            FLAT: {"hs": "const.zero", "hs_ok": "const.one", "per": "const.one",
                   "per_ok": "const.one"}}
    own = STATE + ("dt", "status", "z", "oil_d", "oil_mass", "oil_q0", "oil_mass_evap",
                   "oil_f_evap")
    for shape, kernel in ((FLAT, "oil_stage2_v2_surface"), (DEEP, "oil_stage2_v2_column")):
        module = with_record(record_file, shape)
        spec = _update(module)
        assert spec.function.__name__ == kernel and spec.statuses == ("ALIVE", "SURFACED")
        assert spec.outputs == masses + (COLUMN[1:] if shape is DEEP else ()) + STATE
        names = list(inspect.signature(spec.function).parameters)
        want = {**fields, **seas[shape], **counters, **{n: n for n in own}}
        assert dict(zip(names, spec.inputs, strict=True)) == {
            n: want.get(n, f"const.{n}") for n in names}
        used = {n[6:] for k in module.kernels() for n in k.inputs if n.startswith("const.")}
        assert used <= set(check(module, three_d=shape is DEEP).constants)


def test_record_constants_and_attributes(record_file):
    """The run constants of a record's oil, the attributes in their order and the line of ``kelp
    info``; ``y_max``, ``f_bull`` and ``pct_d`` of the section take the place of the record's and
    are marked as configured.  The attributes come from the preflight result alone.

    Mutants: the record's ``y_max`` in spite of the configured one -> red; the source of an override
    recorded as the record's -> red."""
    module = with_record(record_file)
    pf = check(module)
    for key, value in {**MEDIUM, "rho15": 885.315385, "mu15": 0.0458525183, "pct_d": 18.0,
                       "v2": 1.0, "emulsify": 1.0, "wind_used": 1.0}.items():
        np.testing.assert_allclose(pf.constants[key], value, rtol=2e-8, err_msg=key)
    assert not {"rho_o", "mu_o"} & set(pf.constants)
    assert pf.notes[0] == (
        "record: medium.json (Crude Oil NOS, API 27.4): rho15 885.315 kg m-3, mu15 0.04585 Pa s, "
        "sigma_ow 0.0235 N m-1, Y_max 0.9, F_bull 0.1848, pour point -11.5 degC, %D 18 (record)")
    got = module.attributes(pf, RUN)
    from kelp.engine.preflight import _check_attributes
    assert _check_attributes("oil", got) == got
    names = list(got)
    assert names[names.index("oil_temp_offset") + 1:] == [
        "oil_record", "oil_record_sha256", "oil_record_product_type", "oil_record_api",
        "oil_density_fit", "oil_viscosity_fit", "oil_density_fit_source",
        "oil_viscosity_fit_source", "oil_rho15", "oil_mu15", "oil_sigma_ow",
        "oil_y_max", "oil_y_max_source", "oil_f_bull", "oil_f_bull_source", "oil_pour_point_c",
        "oil_emulsification", "oil_entrainment_caveat"]
    c = pf.constants
    assert got["oil_record_sha256"] == module.canonical_config()["record_sha256"]
    assert {k: got[k] for k in (
        "oil_form", "oil_pct_d_source", "oil_record", "oil_record_product_type", "oil_record_api",
        "oil_density_fit", "oil_viscosity_fit", "oil_y_max", "oil_y_max_source",
        "oil_f_bull_source", "oil_pour_point_c", "oil_emulsification",
        "oil_entrainment_caveat")} == {
        "oil_form": "record", "oil_pct_d_source": "record", "oil_record": "medium.json",
        "oil_record_product_type": "Crude Oil NOS", "oil_record_api": 27.4,
        "oil_density_fit": (c["rho_a"], c["rho_b"]), "oil_viscosity_fit": (c["nu_a"], c["nu_k"]),
        "oil_y_max": 0.9, "oil_y_max_source": "correlation", "oil_f_bull_source": "correlation",
        "oil_pour_point_c": -11.5, "oil_emulsification": "on", "oil_entrainment_caveat": CAVEAT}
    for key, value in pf.metadata.items():
        assert type(value) in (str, int, float), key

    own = with_record(record_file, y_max=0, f_bull=0.25, pct_d=12, emulsification=False)
    pf_own = check(own)
    assert [pf_own.constants[k] for k in ("y_max", "f_bull", "pct_d", "emulsify")] == [
        0.0, 0.25, 12.0, 0.0]
    assert pf_own.notes[0].endswith("Y_max 0 (configured), F_bull 0.25 (configured), pour point "
                                    "-11.5 degC, %D 12 (configured)")
    got_own = module.attributes(pf_own, RUN)
    assert [got_own[f"oil_{k}_source"] for k in ("y_max", "f_bull", "pct_d")] == ["configured"] * 3
    assert got_own["oil_emulsification"] == "off"
    medslik = check(with_record(record_file, evaporation="medslik", p0_bar=0.05, film_m=0.02))
    assert "%D" not in medslik.notes[0] and medslik.constants["pct_d"] == 0.0
    assert {k for k, v in own.canonical_config().items() if v is None} == set(AS_GIVEN)
