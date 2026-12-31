"""Configured runs with ``modules.biofouling`` against expected numbers.

A plastic sphere in the still water of the one-column case of ``tests/_fouling_runs.py``: only its
own settling velocity, computed at the start of every step from its biofilm and the water at its
depth, moves it.  The expected values are those of ``tests/_biofouling_cases.py``; they come from
the published equations, replayed without this package.

* The base run (1 mm, hourly steps): rises against the surface, starts to sink, reaches the bed.
* The same run alive on the bed or retired there, and a clean sphere of 0.1 um.
* Records without temperature or without algae; temperature in kelvin; TEOS-10 water.
* The fields from an auxiliary stream, a production over a denominator of its own, two units.
* Sub-steps of the biofilm; the top of the column; no growth; the guard with vertical mixing.
* Beside ``bgc_traits``; the integrator; a later release; a second realization; float32 output.
* Shards and cut runs equal the whole run; a backward run is refused; the text of ``kelp info``.

Each test names in its docstring the mutant of the source that turns it red.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from kelp.api import seawater
from kelp.core.particles import FailureReason
from tests import _biofouling_cases as cases
from tests import _column_mesh as cm
from tests import _column_runs as cr
from tests import _fouling_runs as fr
from tests import _resume_helpers as rh
from tests._bitwise import assert_bitwise

STATE = ("bf_a", "bf_r_tot", "bf_rho_tot", "bf_w")
STORED = STATE + fr.BF_COUNTERS + ("lon", "lat", "z", "status", "failure_reason")
BOTTOM_HIT = int(FailureReason.BOTTOM_HIT)
SUMMARY = ("biofouling: {} particle-steps with invalid temperature or salinity so far (no fouling, "
           "no settling), {} with an invalid BGC sample so far (decay only), {} with a layer "
           "crossing so far")
OUTER_STEP = "the outer-step guard 'biofilm-depth coupling'"
#: two members of the production, and two of the denominator (sums 1.0 and 1.25)
SPLIT = {"NPP": None, "NPPd3D": (0.5, "mmol m-3 d-1"), "NPPn3D": (0.5, "mmol m-3 d-1"),
         "PhyC": (1.0, "mmol m-3"), "CoccoC": (0.25, "mmol m-3")}
SPLIT_ROLES = {"algae": "DiaC", "npp": ["NPPd3D", "NPPn3D"], "npp_denom": ["PhyC", "CoccoC"]}


@pytest.fixture(scope="module", autouse=True)
def generated(tmp_path_factory):
    """The drivers of every run of this file go into one folder of the test session."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
        yield


@pytest.fixture(scope="module")
def base(generated, tmp_path_factory):
    """The base run."""
    return fr.run(fr.bf_run(tmp_path_factory.mktemp("base") / "run"))


def _assert_same(got: dict, want: dict, names=STORED, *, got_at=(), want_at=(), label="") -> None:
    """The arrays ``names`` equal bit for bit, each at its own index."""
    for name in names:
        assert_bitwise(got[name][got_at], want[name][want_at], f"{label}{name}")


def _biofouling_attrs(t: dict) -> dict:
    head = "biofouling_"
    return {k[len(head):]: v for k, v in t["attrs"].items() if k.startswith(head)}


# ---------------------------------------------------------------------------
# 1. the base run and its ends
# ---------------------------------------------------------------------------

def test_base_run(base):
    """The sphere stays at the surface for four steps while the biofilm grows, sinks from step 4
    on, reaches the bed in step 10 and is ``SETTLED`` there, every property frozen.  Ten steps move
    it by more than half a layer.  The run warns of its long step once and its log names the
    counters; the law, the sub-steps, the step limit and the algae are attributes.

    Mutants: a rising particle at the surface with its speed in the encounter -> red (step 0);
    ``bf_w`` of the biofilm at the start of the step -> red; the unit factor of the production
    applied twice -> red; the settling part of the encounter doubled -> red; a particle exactly at
    the top of the column not held there -> red; no line in the run log -> red."""
    fr.check_rows(base, cases.BF1_ROWS)
    assert fr.first_step(base["bf_w"][0] > 0.0) == cases.BF1_ONSET_STEP
    bed = cases.BF1_BED_STEP
    assert fr.first_step(base["status"][0] != 1) == bed
    assert (base["failure_reason"][0] == BOTTOM_HIT).tolist() == [g >= bed for g in range(14)]
    for name in STATE + ("z",):
        assert (base[name][0, bed:] == base[name][0, bed]).all(), name
    np.testing.assert_allclose([base["bf_r_tot"][0, bed], base["bf_rho_tot"][0, bed]],
                               cases.BF1_GEOMETRY_10, **fr.PROPERTY_TOL)
    assert fr.counters(base) == (0, 0, cases.BF1_LAYER_CROSS_STEPS)

    assert [OUTER_STEP in text and "needs |dt| <= 120 s" in text
            for text in base["warnings"] if "guard" in text] == [True]
    line = SUMMARY.format(0, 0, cases.BF1_LAYER_CROSS_STEPS)
    assert base["log"].splitlines().count(line) == 1
    attrs = _biofouling_attrs(base)
    assert {k: attrs[k] for k in ("law", "n_ode", "outer_step_limit_s", "algae_var")} == {
        "law": "dietrich1982", "n_ode": 1, "outer_step_limit_s": 120.0, "algae_var": "DiaC"}


def test_alive_on_the_bed(base, tmp_path):
    """``bed_outcome: clamp_alive`` over a lit bed with algae: the base run bit for bit up to
    step 9, then alive on the bed, where it collects nothing and grows nothing: the biofilm falls
    in every step by grazing and respiration alone.  When it has lost enough the sphere is lighter
    than the water and leaves the bed, fouls again and comes back.

    Mutants: the bed outcome fixed at ``to_settled`` -> red; ``on_bed`` always 0 (the biofilm
    goes on growing on the bed) -> red; ``z > bed`` for ``z >= bed`` -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", {"bed_outcome": "clamp_alive"}, n_steps=20))
    bed, leaves = cases.BF1_BED_STEP, cases.BF1_FREE_LEAVES
    before = np.s_[:, :bed]
    _assert_same(t, base, STATE + ("z", "status"), got_at=before, want_at=before)
    a, z = t["bf_a"][0], t["z"][0]
    assert (np.diff(a[bed:leaves + 1]) < 0.0).all()
    np.testing.assert_allclose(a[bed:leaves + 1], a[bed] * np.exp(
        -cases.BF1_LOSS / 86400.0 * fr.HOUR * np.arange(leaves - bed + 1)), rtol=1e-12)
    assert (z[bed:leaves] == np.nextafter(100.0, 0.0)).all() and z[leaves] < 100.0 and t["bf_w"][0, leaves] < 0.0
    fr.check_rows(t, cases.BF1_FREE)
    assert (t["status"] == 1).all()
    assert fr.counters(t) == (0, 0, cases.BF1_FREE_LAYER_CROSS_STEPS)


def test_leaves_the_bed_in_a_step_of_two_substeps(tmp_path):
    """A sphere released on the bed (100 m, still water) a little heavier than the water is lighter
    after a minute.  In a step of two minutes, two biofilm sub-steps, it loses film in both and
    leaves the bed in that step: it does not foul in the second one at the depth of the bed.

    Mutant: the bed rule in each sub-step, only while ``w >= 0`` -> red (it stays at 100 m)."""
    rho_w = seawater.state(25.0, 35.0, 100.0, 0.0)[0]
    neutral = (rho_w - 920.0) / (1388.0 - rho_w) * 1e-3 / (3.0 * 2e-16)
    t = fr.run(fr.bf_run(tmp_path / "run", {
        "bed_outcome": "clamp_alive", "law": "stokes", "a0": 1.0003 * neutral, "dt_ode": 60.0},
        seeds=cm.seed_rows([100.0]), dt=120.0, n_steps=1))
    assert t["z"][0, 0] < 100.0 and t["bf_w"][0, 0] < 0.0
    np.testing.assert_allclose(t["bf_a"][0, 0], 1.0003 * neutral * np.exp(
        -cases.BF1_LOSS / 86400.0 * 120.0), rtol=1e-12)


def test_retired_on_the_bed(tmp_path):
    """``bed_outcome: to_retired``: ``RETIRED`` at the bed in step 10, the biofilm frozen after.

    Mutant: the bed outcome fixed at ``to_settled`` -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", {"bed_outcome": "to_retired"}))
    fr.check_rows(t, cases.BF10)
    assert fr.first_step(t["status"][0] != 1) == cases.BF1_BED_STEP
    for name in STATE + ("z",):
        assert (t[name][0, 10:] == t[name][0, 10]).all(), name


def test_clean_small_sphere(tmp_path):
    """A clean sphere of 0.1 um, steps of 600 s between hourly records: Brownian encounters alone
    make it sink from step 9 on.  Its step limit is 3600 s, so nothing is warned.

    Mutants: the temperature of the Brownian motion without its offset to kelvin -> red; the shear
    part of the encounter doubled -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", {"r_pl": 1e-7, "a0": 0.0, "bed_outcome": "clamp_alive"},
                         dt=600.0, n_steps=36))
    fr.check_rows(t, cases.BF2)
    onset = cases.BF2_ONSET_STEP
    assert fr.first_step(t["bf_w"][0] > 0.0) == onset
    np.testing.assert_allclose([t["bf_r_tot"][0, onset], t["bf_rho_tot"][0, onset]],
                               cases.BF2_GEOMETRY_9, **fr.PROPERTY_TOL)
    assert not [text for text in t["warnings"] if "guard" in text]


# ---------------------------------------------------------------------------
# 2. the water and the samples
# ---------------------------------------------------------------------------

def test_record_without_temperature(base, tmp_path):
    """No temperature at record 3: the biofilm of step 2 is kept, the speed is 0, the step is
    counted as one without water and not as one without algae; every later step is the base run
    one step late, bit for bit.

    Mutants: the biofilm advanced in that step -> red; the step counted for the algae too -> red
    (with the algae missing at the same record)."""
    t = fr.run(fr.bf_run(tmp_path / "run", nan_at=("temp", 3), n_steps=6))
    fr.check_rows(t, cases.BF3)
    assert t["bf_a"][0, 3] == t["bf_a"][0, 2]
    _assert_same(t, base, STATE + ("z",), got_at=np.s_[:, 4:6], want_at=np.s_[:, 3:5])
    assert fr.counters(t) == cases.BF3_COUNTERS
    assert t["log"].splitlines().count(SUMMARY.format(*cases.BF3_COUNTERS)) == 1

    nothing = [1.0] * 3 + [np.nan] + [1.0] * 4
    both = fr.run(fr.bf_run(tmp_path / "both", nan_at=("temp", 3), n_steps=6,
                            scalars={"DiaC": (nothing, "mmol m-3")}))
    _assert_same(both, t, label="algae missing too: ")


def test_record_without_algae(tmp_path):
    """No algae at record 3: the biofilm only decays in that step, the sphere keeps its speed, and
    the step is counted as one without a biogeochemical sample.

    Mutant: a missing sample not counted -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", nan_at=("DiaC", 3), n_steps=6))
    fr.check_rows(t, cases.BF3B)
    assert fr.counters(t) == cases.BF3B_COUNTERS
    assert t["log"].splitlines().count(SUMMARY.format(*cases.BF3B_COUNTERS)) == 1


def test_temperature_in_kelvin(tmp_path):
    """298.15 K is the base run at 25 degC.

    Mutant: the offset not subtracted -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", scalars={"temp": (298.15, "K")}))
    fr.check_rows(t, cases.BF1_ROWS)
    assert _biofouling_attrs(t)["temp_offset"] == 273.15


def test_teos10_water(tmp_path):
    """``data.ts_convention: teos10``: salinity 35 is an Absolute Salinity, the water is lighter
    and the sphere sinks earlier.  The convention is in the run record, in the compatibility record
    of the statistics and in the attributes.

    Mutant: the convention not passed to the kernel -> red."""
    import zarr
    from kelp.statistics.store import complete_generations, read_generation
    counts = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
              "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    cfg = fr.bf_run(tmp_path / "run", data={"ts_convention": "teos10"}, statistics=counts,
                    output="out.zarr")
    assert fr.cli("run", cfg, "--resume")[0] == 0
    t = fr.read(cfg.parent / "out.zarr")
    fr.check_rows(t, cases.BF8)
    assert fr.first_step(t["status"][0] != 1) == 10
    assert fr.counters(t) == (0, 0, cases.BF8_LAYER_CROSS_STEPS)
    assert _biofouling_attrs(t)["ts_convention"] == "teos10"
    record = json.loads(zarr.open_group(str(cfg.parent / "out.zarr"), mode="r")
                        .attrs["kelp_run_record"])
    assert record["run"]["data"]["ts_convention"] == "teos10"
    store = str(cfg.parent / "out_stats.zarr")
    compat = read_generation(store, complete_generations(store)[-1])["root_attrs"]["compat"]
    assert json.loads(compat["run"]["text"])["data"]["ts_convention"] == "teos10"


# ---------------------------------------------------------------------------
# 3. the biogeochemical fields
# ---------------------------------------------------------------------------

def test_fields_from_a_stream(tmp_path):
    """Algae and production from an auxiliary stream on the mesh of the run: the base run.

    Mutant: the production of the stream without its unit factor -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", **fr.from_stream(),
                         streams={"algae": "DiaC", "npp": "NPP"}))
    fr.check_rows(t, cases.BF1_ROWS)
    assert fr.counters(t) == (0, 0, cases.BF1_LAYER_CROSS_STEPS)
    attrs = _biofouling_attrs(t)
    assert attrs["bgc_stream"] == "bgc" and attrs["npp_denom"] == "off"


@pytest.mark.parametrize("units", ["mmol m-3", "mol m-3"])
def test_denominator_of_its_own(units, tmp_path):
    """Production 0.5 + 0.5 over a denominator 1.0 + 0.25 of other variables than the algae (1.0):
    the growth of the base run, 0.8 per day; the same with the denominator in mol m-3, whose factor
    comes from its own units.

    Mutants: the denominator not requested, or the algae taken in its place -> red (growth 1.0 per
    day); the denominator converted with the factor of the algae -> red in mol m-3 (growth 1.85
    per day)."""
    scale = {"mmol m-3": 1.0, "mol m-3": 1e-3}[units]
    scalars = {**SPLIT, **{k: (SPLIT[k][0] * scale, units) for k in ("PhyC", "CoccoC")}}
    t = fr.run(fr.bf_run(tmp_path / "run", **fr.from_stream(npp_denom=True), scalars=scalars,
                         streams=SPLIT_ROLES))
    fr.check_rows(t, cases.BF1_ROWS)
    assert fr.first_step(t["status"][0] != 1) == cases.BF1_BED_STEP
    assert fr.counters(t) == (0, 0, cases.BF1_LAYER_CROSS_STEPS)
    attrs = _biofouling_attrs(t)
    assert attrs["npp_denom"] == "on" and attrs["algae_factor"] == 1.0
    assert attrs["npp_denom_factor"] == 1.0 / scale


@pytest.mark.parametrize("member, rows, bed, crossings", [
    (0.5, cases.BF13_MUTANT, cases.BF13_MUTANT_BED_STEP, cases.BF13_MUTANT_LAYER_CROSS_STEPS),
    (500.0, cases.BF13U_MUTANT, cases.BF13U_MUTANT_BED_STEP,
     cases.BF13U_MUTANT_LAYER_CROSS_STEPS)], ids=["one_per_day", "clipped"])
def test_production_over_the_algae(member, rows, bed, crossings, tmp_path):
    """Two members of the production without a denominator of their own: divided by the algae they
    give a growth of 1.0 per day, and with much larger members the largest growth, 1.85 per day;
    the sphere reaches the bed in step 7 or 3.

    Mutants: only the first member read -> red; the growth not limited -> red (the second case)."""
    scalars = {name: (member, "mmol m-3 d-1") for name in ("NPPd3D", "NPPn3D")}
    roles = {k: SPLIT_ROLES[k] for k in ("algae", "npp")}
    t = fr.run(fr.bf_run(tmp_path / "run", **fr.from_stream(), scalars={**scalars, "NPP": None},
                         streams=roles))
    fr.check_rows(t, rows)
    assert fr.first_step(t["status"][0] != 1) == bed
    assert fr.counters(t) == (0, 0, crossings)


def test_one_variable_two_roles(tmp_path):
    """One variable as the algae and inside the list of the denominator (1.0 + 0.25): each role
    sums its own members, so the run is the base run.

    Mutant: the shared name left out of the second role -> red."""
    scalars = {**SPLIT, "CoccoC": None, "PhyC": (0.25, "mmol m-3")}
    t = fr.run(fr.bf_run(tmp_path / "run", **fr.from_stream(npp_denom=True), scalars=scalars,
                         streams={**SPLIT_ROLES, "npp_denom": ["DiaC", "PhyC"]}))
    fr.check_rows(t, cases.BF1_ROWS)
    assert fr.counters(t) == (0, 0, cases.BF1_LAYER_CROSS_STEPS)


def test_without_growth(tmp_path):
    """``growth: none`` on a file without a production: the biofilm is grazed and respired and the
    sphere rises faster.  No attribute speaks of a production.  A unit of the production, even one
    the basis does not allow, is no reason to refuse the run.

    Mutant: the loss of the biofilm left out -> red."""
    cfg = fr.bf_run(tmp_path / "run", {"growth": "none"}, drop=("npp_vars", "npp_units"),
                    scalars={"NPP": None}, n_steps=3)
    t = fr.run(cfg)
    fr.check_rows(t, cases.BF9)
    assert fr.counters(t) == (0, 0, cases.BF9_LAYER_CROSS_STEPS)
    attrs = _biofouling_attrs(t)
    assert attrs["growth"] == "none" and not [name for name in attrs if "npp" in name]
    fr.edit(cfg, lambda doc: doc["modules"]["biofouling"].update(npp_units="mgC_m3_d",
                                                                 basis="nitrogen"))
    assert fr.cli("info", cfg)[0] == 0


# ---------------------------------------------------------------------------
# 4. the step
# ---------------------------------------------------------------------------

def test_sub_steps_of_the_biofilm(base, tmp_path):
    """One step of 7200 s takes two sub-steps of the biofilm and ends with the biofilm of the
    second hourly step; with ``dt_ode: 7200`` it takes one, with another biofilm.

    Mutant: always one sub-step -> red."""
    two = fr.run(fr.bf_run(tmp_path / "two", dt=7200.0, n_steps=1))
    fr.check_rows(two, cases.BF6)
    assert two["bf_a"][0, 0] == base["bf_a"][0, 1]
    one = fr.run(fr.bf_run(tmp_path / "one", {"dt_ode": 7200.0}, dt=7200.0, n_steps=1))
    fr.check_rows(one, cases.BF6_ONE_SUBSTEP)
    assert [_biofouling_attrs(t)["n_ode"] for t in (two, one)] == [2, 1]


def test_rising_below_the_surface(tmp_path):
    """Released at 0.5 m the sphere really rises, so its speed counts in the encounter, and it is
    clamped at the surface.

    Mutant: the top of the column 1 m too deep -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", seeds=cm.seed_rows([0.5]), n_steps=1))
    fr.check_rows(t, cases.BF7)


def test_top_of_the_column_at_5_m(tmp_path):
    """Interfaces from 5 to 105 m: a sphere released at 5 m is at the top and held there.

    Mutant: the top of the column taken as 0 -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", seeds=cm.seed_rows([5.0]), n_steps=1,
                         levels=(5.0, 10.0, 20.0, 35.0, 65.0, 105.0)))
    fr.check_rows(t, cases.BF7B)


def test_guard_with_vertical_mixing(base, tmp_path):
    """``guard.w_max: 0.05`` with a constant A_z: the run warns that a sub-step may cross a layer
    and names the 72 sub-steps that avoid it.  The biofilm of the first step is that of the base
    run bit for bit, since it is made before the diffusion.  Without the key neither run warns of
    a layer, and the attribute reads ``none``.

    Mutant: the sub-step guard left out -> red."""
    mixing = {"enabled": True, "az_enabled": True, "az_const": 1e-4, "seed": 1}
    t = fr.run(fr.bf_run(tmp_path / "guard", {"guard": {"w_max": 0.05}}, diffusion=mixing,
                         n_steps=2))
    crossing = [text for text in t["warnings"] if "guard 'layer crossing'" in text]
    assert len([text for text in crossing if "sub-step guard" in text
                and "N_sub = 72 satisfies it" in text]) == 1
    assert len([text for text in crossing if "outer-step guard" in text]) == 1
    free = fr.run(fr.bf_run(tmp_path / "free", diffusion=mixing, n_steps=2))
    assert not [text for text in free["warnings"] + base["warnings"] if "layer crossing'" in text]
    for run in (t, free):
        assert run["bf_a"][0, 0] == base["bf_a"][0, 0]
    names = ("guard_w_max", "n_sub", "dt_sub_s")
    assert [_biofouling_attrs(t)[k] for k in names] == [0.05, 1, 3600.0]
    assert [_biofouling_attrs(free)[k] for k in names] == ["none", 1, 3600.0]


def test_beside_bgc_traits(base, tmp_path):
    """With ``bgc_traits``, whose weight decays meanwhile, the biofilm and the path are those of
    the base run bit for bit.

    Mutant: the pair refused -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", beside={"bgc_traits": {"m0": 1e-5}}))
    assert (np.diff(t["bgc_n"][0, :cases.BF1_BED_STEP]) < 0.0).all()
    _assert_same(t, base)


def test_rk4_equals_euler_in_still_water(base, tmp_path):
    """The biofilm advances once per step and its speed is held over the stages: in still water
    ``integrator: rk4`` gives the Euler run bit for bit.

    Mutant: the biofilm advanced at every stage -> red."""
    t = fr.run(fr.bf_run(tmp_path / "run", integrator="rk4"))
    assert t["attrs"]["integrator"] == "rk4"
    _assert_same(t, base)


# ---------------------------------------------------------------------------
# 5. releases, realizations, precision
# ---------------------------------------------------------------------------

def test_delayed_release_starts_from_a0(base, tmp_path):
    """A second sphere released at step 2: no value before its release; until then a restart holds
    the biofilm ``a0`` with its radius and density and the speed 0; then the base run bit for bit,
    two steps late, whatever the first sphere does.

    Mutant: the biofilm not advanced in the step a particle is released in -> red."""
    seeds = [(cm.SEED_LON, cm.SEED_LAT, 0.0, 0.0), (cm.SEED_LON, cm.SEED_LAT, 0.0, 2 * fr.HOUR)]
    cfg = fr.bf_run(tmp_path / "run", seeds=seeds)
    assert fr.cli("run", cfg, "--resume", "--stop-every", "1")[0] == 75
    held = cr.restart_arrays(cfg.parent / "out_restart.nc")
    assert held["extra_bf_a"][1] == fr.BF["a0"]
    np.testing.assert_allclose([held[f"extra_{name}"][1] for name in STATE[1:]],
                               cases.BF1_RELEASE, **fr.PROPERTY_TOL)
    assert fr.cli("run", cfg, "--resume")[0] == 0
    t = fr.read(cfg.parent / "out.nc")
    np.testing.assert_allclose(t["bf_a"][1, 2], cases.BF1_ROWS[0][2], **fr.PROPERTY_TOL)
    for name in STATE + ("z",):
        assert np.isnan(t[name][1, :2]).all(), name
        assert_bitwise(t[name][1, 2:], base[name][0, :-2], name)
        assert_bitwise(t[name][0], base[name][0], name)


def test_second_realization_starts_clean(tmp_path):
    """``num_runs: 2`` one record apart, with a production that differs from record to record: the
    second realization is the single run from its own start record bit for bit, so it starts from
    ``a0`` and not from the biofilm of the first.

    Mutant: the properties of the first realization carried into the second -> red."""
    npp = {"NPP": ([0.8, 0.4] + [0.1 * k for k in range(1, 11)], None)}
    kw = dict(scalars=npp, n_steps=6, n_time=12)
    fr.execute(fr.bf_run(tmp_path / "two", time_={"num_runs": 2, "run_interval": 1}, **kw))
    first, second = (fr.read(tmp_path / "two" / f"out_r{k}.nc") for k in range(2))
    single = fr.run(fr.bf_run(tmp_path / "single", time_={"start_time_idx": 1}, **kw))
    np.testing.assert_allclose(first["bf_a"][0, 0], cases.BF1_ROWS[0][2], **fr.PROPERTY_TOL)
    assert second["bf_a"][0, 0] != first["bf_a"][0, 0]
    _assert_same(second, single, STORED + ("time",))


def test_float32_output_and_resume(base, tmp_path):
    """``numerics.output_float32``: every record is the float32 of the base run, and the run cut
    every 5 steps is the uncut run, records and restart, since the restart stays in float64.

    Mutant: the restart written from float32 values -> red."""
    kw = dict(numerics={"output_float32": True}, output="out.zarr")
    whole = fr.uncut(fr.bf_run(tmp_path / "whole", **kw))
    t = fr.read(whole["traj"])
    for name in STATE + ("z",):
        assert t[name].dtype == np.float32, name
        assert_bitwise(t[name], base[name].astype(np.float32), name)
    assert t["bf_a"][0, 10] == np.float32(cases.BF1_ROWS[10][2])
    cut = fr.bf_run(tmp_path / "cut", **kw)
    assert fr.legs(cut, 5) == [75, 75, 0]
    fr.assert_same_outputs(cut.parent, whole, "float32")


# ---------------------------------------------------------------------------
# 6. shards, cut runs, backward, kelp info
# ---------------------------------------------------------------------------

DEPTHS = (0.0, 0.0, 3.0, 12.0, 40.0, 70.0, 99.0)


def test_shards(tmp_path):
    """Seven spheres at six depths in two shards of 4 and 3, merged: the whole run bit for bit,
    the counters included, which differ between the particles.

    Mutant: every particle given the layer thickness of the first one of its shard -> red."""
    cfg = fr.bf_run(tmp_path / "whole", seeds=cm.seed_rows(DEPTHS), output="out.zarr")
    whole = fr.uncut(cfg)
    t = fr.read(whole["traj"])
    assert len(np.unique(t["bf_layer_cross_steps"])) > 1
    fr.check_rows(t, cases.BF1_ROWS)
    parts = fr.shards(cfg, tmp_path / "shards", 2)
    tracks = [str(fr.uncut(part)["traj"]) for part in parts]
    assert sorted(fr.read(p)["z"].shape[0] for p in tracks) == [3, 4]
    import concat_trajectories
    fr.quietly(lambda: concat_trajectories.main([str(tmp_path / "m.zarr"), *tracks]))
    rh.assert_stores_bitwise(tmp_path / "m.zarr", whole["traj"],
                             skip_attrs=("kelp_run_record", "sharded_from"), label="shards")


def test_restart(tmp_path):
    """The base run cut every 5 steps (legs of 6, 5 and 3 steps): the uncut store and restart bit
    for bit.  The line of the last leg in the run log names the totals of the whole run.

    Mutant: the biofilm at the start of a leg set back to ``a0`` -> red."""
    whole = fr.uncut(fr.bf_run(tmp_path / "whole", output="out.zarr"))
    cut = fr.bf_run(tmp_path / "cut", output="out.zarr")
    codes, logs = zip(*(fr.cli("run", cut, "--resume", "--stop-every", "5") for _leg in range(3)))
    assert codes == (75, 75, 0)
    fr.assert_same_outputs(cut.parent, whole, "cut every 5 steps")
    fr.check_rows(fr.read(cut.parent / "out.zarr"), cases.BF1_ROWS)
    line = SUMMARY.format(0, 0, cases.BF1_LAYER_CROSS_STEPS)
    assert [line in log.splitlines() for log in logs] == [False, True, True]


def test_backward_refused(tmp_path):
    """``time_dir: -1`` is refused by the module before anything is written, with one text in
    ``kelp run`` and ``kelp info``, also with the bed outcome that a backward run could have.

    Mutant: the module allows backward runs -> red."""
    cfg = fr.bf_run(tmp_path / "run", {"bed_outcome": "clamp_alive"}, n_steps=2,
                    mode={"time_dir": -1.0}, time_={"start_time_idx": 3})
    assert "biofouling" in fr.refused_backward(cfg)


INFO_BLOCK = [
    "      properties:    bf_a float64 initial 450000000000.0, bf_invalid_bgc_steps int32 initial "
    "0, bf_invalid_ts_steps int32 initial 0, bf_layer_cross_steps int32 initial 0, bf_r_tot "
    "float64 initial 0.0010829321328319995, bf_rho_tot float64 initial 1019.496062992126, bf_w "
    "float64 initial 0.0",
    "      output:        bf_a, bf_r_tot, bf_rho_tot, bf_w",
    "      per trajectory: bf_invalid_bgc_steps, bf_invalid_ts_steps, bf_layer_cross_steps",
    "      writes:        boundary.bottom, extras.bf_a, extras.bf_invalid_bgc_steps, "
    "extras.bf_invalid_ts_steps, extras.bf_layer_cross_steps, extras.bf_r_tot, extras.bf_rho_tot, "
    "extras.bf_w, velocity.vertical",
    "      reads:         none",
    "      backward:      refuse",
    "      capability:    allowed (row default)",
    "      outcomes:      surface clamp_alive, bottom to_settled"]
INFO_COLUMN = "  Column step:       N_sub 1, dt_sub 3600 s, 1 vertical velocity term"
INFO_NOTE = ("  modules.biofouling: law dietrich1982, growth npp, n_ode 1 (dt_ode 3600 s); outer "
             "step limit 120 s; guard w_max none, layer_fraction 0.5; temp temp [degC], salt salt "
             "(eos80); algae DiaC (factor 1.0), npp NPP (factor 1.1574074074074073e-05)")


def test_info(tmp_path):
    """The block of ``kelp info``, the column step and the line on the law, the guards and the
    fields; the run log prints the same line once.

    Mutant: a factor of a field left out of the line -> red."""
    cfg = fr.bf_run(tmp_path / "run", n_steps=1)
    lines, block = fr.info_block(cfg, "biofouling")
    assert block == INFO_BLOCK
    assert lines.count(INFO_COLUMN) == 1 and lines.count(INFO_NOTE) == 1
    assert fr.run(cfg)["log"].splitlines().count(INFO_NOTE) == 1
