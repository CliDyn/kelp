"""The declaration of ``modules.regulated_sinking``: the settings and their refusals, the
properties, the DIN field, the preflight, the attributes and the ``kelp info`` line.

Every refusal is compared whole, in ``load_config`` (or the run) and in ``kelp info``.  Where the
module runs is in ``tests/test_biofouling_config.py`` (``test_mesh_and_integrator_scope``).
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from kelp.api import ids
from kelp.engine import registry
from kelp.modules import regulated_sinking as reg
from tests._fouling_config import (DAY, RS, RS_STREAM, attributes, column_run, load_refusal,
                                   planned, preflight_refusal, run_refusal, without)

NAN, INF = math.nan, math.inf
NOT_FINITE = "; valid: a finite number"
LOGISTIC = {"law": "logistic"}


@pytest.fixture(autouse=True)
def _own_folders(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})


def _parse(**changes):
    return reg.RegulatedSinking.parse_config({**RS, **changes})


# ---------------------------------------------------------------------------
# the settings
# ---------------------------------------------------------------------------

def _outside(key, value, valid, **law):
    return ({key: value, **law}, f"{key}: {value!r}; valid: a finite number {valid}")


def _foreign(key, other, law):
    return ({"law": law, key: 0.7},
            f"{key}: belongs to the {other} law; this module runs law {law}")


#: name -> (changed keys, the whole message)
REFUSED = {
    "surface": ({"surface_outcome": "to_surfaced"},
                "surface_outcome: to_surfaced; a cell at the surface keeps its sinking index and "
                "sinks again, so it is held there alive; valid: clamp_alive"),
    "bed": ({"bed_outcome": "to_surfaced"},
            "bed_outcome: 'to_surfaced'; valid: clamp_alive, to_settled, to_retired"),
    "law": ({"law": "linear"}, "law: 'linear'; valid: relax, logistic"),
    "w_order": ({"w_min": 2.0, "w_max": 1.0},
                "w_min: 2.0 is above w_max 1.0; valid: w_min <= w_max (m/d, positive down)"),
    "w_order_close": ({"w_min": math.nextafter(1.1, 2.0)},
                      f"w_min: {math.nextafter(1.1, 2.0)!r} is above w_max 1.1; valid: w_min <= "
                      "w_max (m/d, positive down)"),
    "tau": _outside("tau", 0.0, "> 0 (h)"),
    "k_n": _outside("k_n", 0.0, "> 0 (mmol m-3)"),
    "n_dep": _outside("n_dep", 0.0, "> 0 (mmol m-3)", **LOGISTIC),
    "tau_r": _outside("tau_r", 0.0, "> 0 (h)", **LOGISTIC),
    "s_floor_one": _outside("s_floor", 1.0, "in (0, 1)", **LOGISTIC),
    "s_floor_zero": _outside("s_floor", 0.0, "in (0, 1)", **LOGISTIC),
    "s0_low": _outside("s0", -0.5, "in [0, 1]"),
    "s0_high": _outside("s0", 2.0, "in [0, 1]"),
    "s0_below": _outside("s0", math.nextafter(0.0, -1.0), "in [0, 1]"),
    "s0_above": _outside("s0", math.nextafter(1.0, 2.0), "in [0, 1]"),
    "interval": _outside("max_bgc_interval_s", 0.0, "> 0 (s)"),
    # finite before any range is read, also for a key of the other law
    "tau_inf": ({"tau": INF}, "tau: inf" + NOT_FINITE),
    "tau_r_inf": ({"tau_r": INF}, "tau_r: inf" + NOT_FINITE),
    "k_n_inf": ({"k_n": INF}, "k_n: inf" + NOT_FINITE),
    "n_dep_inf": ({"n_dep": INF, **LOGISTIC}, "n_dep: inf" + NOT_FINITE),
    "s0_nan": ({"s0": NAN}, "s0: nan" + NOT_FINITE),
    "w_min_nan": ({"w_min": NAN}, "w_min: nan" + NOT_FINITE),
    "finite_first": ({"tau": 0.0, "s0": NAN}, "s0: nan" + NOT_FINITE),
    "boolean": ({"s0": True}, "s0: True" + NOT_FINITE),
    # the keys of the other law
    "foreign_k_n": _foreign("k_n", "relax", "logistic"),
    "foreign_n_dep": _foreign("n_dep", "logistic", "relax"),
    "foreign_tau_r": _foreign("tau_r", "logistic", "relax"),
    "foreign_s_floor": _foreign("s_floor", "logistic", "relax"),
    # the field and the guard
    "din_units": ({"din_units": "mg_m3"}, "din_units: 'mg_m3'; valid: mmol_m3, mol_m3"),
    "din_list": ({"din_var": ["DIN"]},
                 "din_var: ['DIN']; valid: a variable name of the run's dataset"),
    "stream_primary": ({"bgc_stream": "primary"},
                       "bgc_stream: 'primary'; valid: the name of a stream of data.aux_streams"),
    "guard_w_max": ({"guard": {"w_max": 0.1}},
                    "guard: unknown key w_max; valid: layer_fraction"),
    "guard_fraction": ({"guard": {"layer_fraction": 0.0}},
                       "guard.layer_fraction: 0.0; valid: a number in (0, 1]"),
    "guard_number": ({"guard": 1}, "guard: 1; valid: a mapping with layer_fraction"),
    "unknown": ({"m0": 1.0}, f"unknown key m0; valid: {', '.join(reg.KEYS)}"),
}


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_refused_settings(name, tmp_path):
    """Each refused with its whole message, the same in ``kelp info``.  Mutants: a key of the
    other law ignored; a bound's comparison made open or closed -> red on their rows."""
    changes, message = REFUSED[name]
    assert load_refusal(tmp_path, "regulated_sinking", {**RS, **changes}) == message


@pytest.mark.parametrize("key,message", [
    ("surface_outcome", "surface_outcome is required; valid: clamp_alive"),
    ("bed_outcome", "bed_outcome is required; valid: clamp_alive, to_settled, to_retired")])
def test_required_settings(key, message, tmp_path):
    assert load_refusal(tmp_path, "regulated_sinking", without(RS, key)) == message


def test_variable_beside_a_stream(tmp_path):
    """``din_var`` beside ``bgc_stream`` is refused though it is the default.  Mutant: the value
    compared with the default in place of the key looked for -> red."""
    text = load_refusal(tmp_path, "regulated_sinking", {**RS_STREAM, "din_var": "DIN"},
                        streams=("din",))
    assert text == ("din_var: the stream 'bgc' names the variable in "
                    "data.aux_streams.bgc.variables; remove din_var")


def test_accepted_bounds():
    for changes in ({"w_min": 1.0, "w_max": 1.0}, {"w_min": -2.0, "w_max": -1.0}, {"s0": 0.0},
                    {"s0": 1}, {"guard": None}, {"guard": {"layer_fraction": 1.0}},
                    {"bed_outcome": "clamp_alive"}, {"bed_outcome": "to_retired"},
                    {**LOGISTIC, "s_floor": math.nextafter(1.0, 0.0)}):
        _parse(**changes)


def test_canonical_config():
    """Every key with its default, without the keys of the other law and of the source not in
    use; it parses to itself.  Mutant: ``din_var`` kept with a stream -> red."""
    speeds = {"w_min": 0.0, "w_max": 1.1, "tau": 25.0}
    tail = {"s0": 0.0, "din_var": "DIN", "din_units": None, "guard": {"layer_fraction": 0.5},
            "surface_outcome": "clamp_alive", "bed_outcome": "to_settled",
            "max_bgc_interval_s": 432000.0}
    logistic = {"n_dep": 0.5, "tau_r": 24.0, "s_floor": 1.0 / 101.0}
    for section, want in (
            (RS, {"law": "relax", **speeds, "k_n": 1.95, **tail}),
            ({**RS, **LOGISTIC}, {"law": "logistic", **speeds, **logistic, **tail}),
            (RS_STREAM, {"law": "relax", **speeds, "k_n": 1.95, "bgc_stream": "bgc",
                         **without(tail, "din_var")})):
        got = reg.RegulatedSinking.parse_config(section).canonical_config()
        assert got == want and list(got) == [k for k in reg.KEYS if k in want]
        assert reg.RegulatedSinking.parse_config(got).canonical_config() == got


# ---------------------------------------------------------------------------
# the declaration
# ---------------------------------------------------------------------------

def test_declaration():
    """The id, the properties (24 bytes per particle, all in the restart), the resources, the
    outcomes, the refusal of backward runs.  Mutant: ``backward_policy`` ALLOW -> red."""
    m = _parse()
    assert (m.name, m.version, m.module_id) == ("regulated_sinking", "1", 40)
    assert ids.BUILTIN_MODULE_IDS["regulated_sinking"] == 40
    props = m.properties()
    assert [(p.name, p.dtype, p.units, p.scope) for p in props] == [
        ("rs_s", "float64", "1", "record"), ("rs_w", "float64", "m s-1", "record"),
        ("rs_invalid_din_steps", "int32", "1", "trajectory"),
        ("rs_layer_cross_steps", "int32", "1", "trajectory")]
    assert all(p.restart and p.to_write for p in props)
    assert sum(np.dtype(p.dtype).itemsize for p in props) == 24
    assert set(m.resources().writes) == {"velocity.vertical", "boundary.bottom"}
    assert set(_parse(bed_outcome="clamp_alive").resources().writes) == {"velocity.vertical"}
    assert [o.name for o in (m.boundaries().surface, m.boundaries().bottom)] == [
        "CLAMP_ALIVE", "TO_SETTLED"]
    assert m.backward_policy().name == "REFUSE" and m.rng_streams() == {}
    assert not hasattr(m, "reads_ts_convention")


def test_backward_refused(tmp_path):
    """A backward run is refused by the module's policy with ``clamp_alive`` at the bed, where no
    outcome refuses it first.  Mutant: ``backward_policy`` ALLOW -> red."""
    text = load_refusal(tmp_path, "regulated_sinking", {**RS, "bed_outcome": "clamp_alive"},
                        time_dir=-1.0)
    assert text == "backward tracking refused by the module (backward policy refuse)"


def test_required_field():
    def field(section):
        (f,) = reg.RegulatedSinking.parse_config(section).required_fields()
        return f.stream, f.var, f.source_var, f.role, f.max_interval_s
    assert field(RS) == ("primary", "din", "DIN", "passive_step", 432000.0)
    assert field({**RS, "din_var": "no3"})[2] == "no3"
    assert field({**RS_STREAM, "max_bgc_interval_s": DAY}) == ("bgc", "din", None, "passive_step",
                                                               DAY)


def test_kernels():
    """The kernel of the law, its inputs the arguments of the function in their order.
    Mutant: ``tau`` and ``tau_r`` swapped in the list -> red."""
    for law in ("relax", "logistic"):
        update, term = _parse(law=law).kernels()
        assert update.function is getattr(reg, f"rs_{law}")
        args = [x.split(".")[-1] + ("_ok" if x.startswith("field_ok.") else "")
                for x in update.inputs]
        assert args == list(inspect.signature(update.function).parameters)
        assert update.outputs == ("rs_s", "rs_w", "rs_invalid_din_steps", "rs_layer_cross_steps")
        assert (update.hook, update.statuses) == ("update_state", ("ALIVE",))
        assert (term.hook, term.function, term.inputs, term.outputs) == (
            "vertical_velocity", reg.rs_w_term, ("rs_w", "time_dir"), ("dw",))


def test_initials():
    """The release values: ``s0`` and the speed at it, in m s-1.  Mutant: the speed at release
    ``w_max s0`` -> red with ``w_min`` other than 0."""
    def initials(**changes):
        return {p.name: p.initial for p in _parse(**changes).properties()}
    got = initials(s0=0.3)
    assert got["rs_s"] == 0.3
    assert got["rs_w"] == pytest.approx(0.3 * 1.1 / DAY, rel=1e-15)
    got = initials(w_min=-2.0, w_max=1.0, s0=0.25)
    assert got["rs_w"] == pytest.approx(-1.25 / DAY, rel=1e-15)


# ---------------------------------------------------------------------------
# the preflight
# ---------------------------------------------------------------------------

def test_constants(tmp_path):
    """The run constants: the speeds in m s-1, the times in s.  Mutant: ``tau_r`` left in
    hours -> red."""
    _, pf, _, _ = planned(tmp_path, "regulated_sinking", {**RS, "w_min": -2.0})
    assert dict(pf.constants) == {"w_min": -2.0 / DAY, "w_max": 1.1 / DAY, "tau": 90000.0,
                                  "k_n": 1.95, "din_f": 1.0, "layer_fraction": 0.5}
    _, pf, _, _ = planned(tmp_path, "regulated_sinking", {**RS, **LOGISTIC, "n_dep": 0.7})
    assert dict(pf.constants) == {"w_min": 0.0, "w_max": 1.1 / DAY, "tau": 90000.0, "n_dep": 0.7,
                                  "tau_r": 86400.0, "s_floor": 1.0 / 101.0, "din_f": 1.0,
                                  "layer_fraction": 0.5}


@pytest.mark.parametrize("w_min,w_max,bound", [
    (-2.0, 1.0, 2.0 / 86400.0), (0.0, 1.1, 1.1 / 86400.0), (-3.0, -1.0, 3.0 / 86400.0)])
def test_layer_guard(w_min, w_max, bound, tmp_path):
    """The guards take the larger of the two speeds: a step that crosses more than half of the
    thinnest layer (10 m) warns.  Mutant: ``w_max`` alone -> red with ``w_min = -2``."""
    section = {**RS, "w_min": w_min, "w_max": w_max}
    longest = 5.0 / bound
    for az, dt, n_outer in ((False, 0.999 * longest, 0), (True, 1.001 * longest, 1)):
        _, pf, plan, caught = planned(tmp_path, "regulated_sinking", section, dt=dt, az=az)
        (outer,) = pf.outer_guards
        assert (outer.name, outer.dt_max) == ("layer crossing", pytest.approx(longest, rel=1e-14))
        assert [g.action for g in pf.substep_guards] == (["warn"] if az else [])
        assert len([w for w in caught if "outer-step guard 'layer crossing'" in w]) == n_outer
        assert attributes(plan, "regulated_sinking")["guard_w_max"] == bound


def test_no_guard_without_speed(tmp_path):
    """Neutral cells have no guard.  Mutant: the bound formed at speed 0 -> red (a division by
    zero)."""
    _, pf, plan, _ = planned(tmp_path, "regulated_sinking", {**RS, "w_max": 0.0}, az=True)
    assert (pf.substep_guards, pf.outer_guards) == ((), ())
    assert attributes(plan, "regulated_sinking")["guard_w_max"] == 0.0


@pytest.mark.parametrize("attr,key,want", [
    ("mmol/m3", None, 1.0), ("mmol m-3", None, 1.0), ("mol/m3", None, 1e3), ("mol m-3", None, 1e3),
    ("umol/kg", "mmol_m3", 1.0), ("mmol/m3", "mol_m3", 1e3), (None, "mol_m3", 1e3)])
def test_din_factor(attr, key, want, tmp_path):
    section = {**RS, **({} if key is None else {"din_units": key})}
    _, pf, _, _ = planned(tmp_path, "regulated_sinking", section, units={"DIN": attr})
    assert pf.constants["din_f"] == want


def test_unknown_units(tmp_path):
    """Mutant: an unknown unit taken as 1 -> red."""
    text = ("modules.regulated_sinking: the units {} of din ({}) are not known; valid: set "
            "din_units to mmol_m3 or mol_m3")
    cfg = column_run(tmp_path / "a", "regulated_sinking", RS, units={"DIN": "mg m-3"})
    assert run_refusal(cfg) == text.format("'mg m-3'", "DIN")
    (tmp_path / "b").mkdir()
    assert preflight_refusal(tmp_path / "b", "regulated_sinking", RS_STREAM,
                             streams={"din": None}) == text.format("None", "stream bgc")


# ---------------------------------------------------------------------------
# the field of a run
# ---------------------------------------------------------------------------

def test_missing_variable(tmp_path):
    cfg = column_run(tmp_path, "regulated_sinking", RS, drop=("DIN",))
    assert run_refusal(cfg).startswith(
        "modules.regulated_sinking: din_var: the variable 'DIN' is not in the run's dataset (needed "
        "once per step for din); valid: a variable of data.ncinput or data.ncinput_scalars (there: ")


@pytest.mark.parametrize("stream", [False, True])
def test_field_without_depth(stream, tmp_path):
    """A DIN map of the surface is not spread over the water column.  Mutant:
    ``field_has_depth`` not asked -> red."""
    cfg = column_run(tmp_path, "regulated_sinking", RS_STREAM if stream else RS, flat=("DIN",),
                     stream={"din": "DIN"} if stream else None)
    assert run_refusal(cfg) == (
        f"modules.regulated_sinking: din ({'stream bgc' if stream else 'DIN'}) has no vertical "
        "dimension; the module samples it at the particle's depth and does not spread a surface or "
        "column field over the water column; valid: a 3-D variable")


def test_stream_units_disagree(tmp_path):
    """A DIN summed from two members in two units is refused, also with ``din_units``."""
    cfg = column_run(tmp_path, "regulated_sinking", {**RS_STREAM, "din_units": "mmol_m3"},
                     stream={"din": ["DIN", "PhyC"]}, units={"PhyC": "mol/m3"})
    assert "the variables of role din carry different units" in run_refusal(cfg)


def test_record_interval(tmp_path):
    """Records six days apart are refused by the limit of five days.  Mutant: the limit not
    passed to the requirement -> red."""
    text = run_refusal(column_run(tmp_path, "regulated_sinking", RS, record_dt=6 * DAY))
    assert text.startswith("modules.regulated_sinking: data.ncinput: role din: the interval "
                           "between records 0 and 1 ")
    assert text.endswith("longer than the limit of 432000 s of modules.regulated_sinking; give the "
                         "records at the module's cadence, or raise "
                         "modules.regulated_sinking.max_bgc_interval_s")


# ---------------------------------------------------------------------------
# the attributes, the lines
# ---------------------------------------------------------------------------

def test_attributes(tmp_path):
    """The global attributes in their order, the settings in their own units: the keys of the
    law in use, the variable or the stream, the record interval only when it is not the
    default.  Mutants: the keys of both laws written; ``guard_w_max`` in m d-1 -> red."""
    def same(section, want, **kw):
        _, _, plan, _ = planned(tmp_path, "regulated_sinking", section, dt=600.0, **kw)
        got = attributes(plan, "regulated_sinking")
        assert got == want and list(got) == list(want)
        assert all(type(v) in (str, int, float) for v in got.values()), got

    tail = {"guard_w_max": 2.0 / DAY, "guard_layer_fraction": 0.5,
            "surface_outcome": "clamp_alive", "bed_outcome": "to_settled", "n_sub": 1,
            "dt_sub_s": 600.0, "dz_min_m": 10.0}
    speeds = {"w_min": -2.0, "w_max": 1.0, "tau": 25.0}
    up = {"w_min": -2.0, "w_max": 1.0}
    same({**RS, **up}, {"law": "relax", **speeds, "k_n": 1.95, "s0": 0.0, "din_var": "DIN",
                        "din_factor": 1.0, **tail})
    same({**RS_STREAM, **up, **LOGISTIC, "s0": 0.5, "max_bgc_interval_s": DAY},
         {"law": "logistic", **speeds, "n_dep": 0.5, "tau_r": 24.0, "s_floor": 1.0 / 101.0,
          "s0": 0.5, "bgc_stream": "bgc", "din_factor": 1e3, **tail,
          "max_bgc_interval_s": 86400.0}, streams={"din": "mol/m3"})


def test_note(tmp_path):
    """The line of ``kelp info`` and the run summary, of each law and source."""
    def line(section, **kw):
        _, pf, plan, _ = planned(tmp_path, "regulated_sinking", section, **kw)
        (note,) = pf.notes
        assert "  modules.regulated_sinking: " + note in plan.lines
        return note
    assert line({**RS, "w_min": -2.0, "w_max": 0.864}) == (
        "law relax, w -2 .. 0.864 m/d, tau 25 h, k_n 1.95, s0 0; din DIN (factor 1.0); guard w_max "
        "2.31481e-05 m/s, layer_fraction 0.5")
    assert line({**RS_STREAM, **LOGISTIC, "s0": 0.5, "w_max": 0.864, "s_floor": 0.01},
                streams={"din": "mol/m3"}) == (
        "law logistic, w 0 .. 0.864 m/d, tau 25 h, n_dep 0.5, tau_r 24 h, s_floor 0.01, s0 0.5; "
        "din stream bgc role din (factor 1000.0); guard w_max 1e-05 m/s, layer_fraction 0.5")


def test_leg_summary():
    """The totals of the two counters, summed in 64 bits.  Mutants: ``leg_summary`` left out; the
    sum in the counters' own 32 bits -> red."""
    def line(a, b):
        return _parse().leg_summary({"rs_s": np.zeros(2),
                                     "rs_invalid_din_steps": np.array(a, np.int32),
                                     "rs_layer_cross_steps": np.array(b, np.int32)})
    text = ("regulated_sinking: {} particle-steps with an invalid DIN sample so far (index held), "
            "{} with a layer crossing so far")
    assert line([0, 1], [2, 2]) == text.format(1, 4)
    top = 2 ** 31 - 1
    assert line([top, top], [0, 0]) == text.format(2 * top, 0)


@pytest.mark.parametrize("law", ["relax", "logistic"])
def test_configured_run(law, tmp_path):
    """A run of two steps moves the particles by ``rs_w``; ``kelp info`` accepts it."""
    from tests.test_primary_passive import _info, _run
    cfg = column_run(tmp_path, "regulated_sinking", {**RS, "law": law, "s0": 0.5})
    assert f"modules.regulated_sinking: law {law}, " in _info(cfg)
    got = _run(cfg)
    s, w, z = (got[name] for name in ("rs_s", "rs_w", "z"))
    assert np.all(s[:, 1] < s[:, 0]) and np.all(s[:, 0] < 0.5)     # a DIN of 5 is replete
    np.testing.assert_allclose(w, 1.1 / DAY * s, rtol=1e-14)
    np.testing.assert_allclose(z[:, 1] - z[:, 0], 3600.0 * w[:, 1], rtol=1e-9)
