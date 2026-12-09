"""Fixed-point quantities and the int64 headroom with step bounds.

A sampled quantity ``x`` enters an integer sum as ``I(x) = rint(x / quantum)``
(half to even), tested against its bound ``i_max = int(rint(max / quantum))``
in float64 before the cast to int64, so a sample too large for int64 is
flagged as beyond its bound and never wraps.  ``i_max`` stays below ``2**53``
so that every bound test is exact in float64.

The headroom bound of an accumulator is ``scope_particles x steps x
multiplicity x max_term < 2**63`` with ``steps`` the smaller of the array's
step bound and the scope's steps.  An accumulator without a step bound and
without quantities keeps the original arithmetic and message; the message of
the others names a quantum that passes (under a key the parser accepts) and
the axes that bound the steps per bin.

Synthetic configurations only.
"""
from __future__ import annotations

import copy
import dataclasses
import re
from pathlib import Path

import numpy as np
import pytest

from kelp.core.config import NumericsConfig
from kelp.core.particles import make_state
from kelp.statistics.base import (INT64_BOUND, Accumulator, DenseArray, Statistic,
                                  check_headroom, register_item)
from kelp.statistics.clock import (AgeBins, StatsClock, age_seconds, age_step_bound,
                                   every_steps_bound, resolve_windows, window_step_bound)
from kelp.statistics.config import ItemSpec, WindowSpec, parse_statistics
from kelp.statistics.quantities import (Quantity, integer_samples, resolve_quantities,
                                        rounded)
from tests import _stats_synth as synth

#: A 3-D section with one item; the quantities do not depend on the items.
SECTION_3D = {"items": [{"name": "lost", "type": "failures", "by": []}]}
#: The bound of u at the default quantum and max.
Q_U = Quantity("u", "m s-1", 1e-3, 6.0, 6000)

#: The refusals of an accumulator without step bound and quantities, as the
#: original check wrote them (a count, and a weight twin with max term 7).
FORMAT1_MESSAGE = (
    "statistics item 'presence': the accumulator 'count' could reach 1099511627776 particles "
    "x 1073741824 steps x 1 (multiplicity) x 1 (max term) = 1180591620717411303424 >= 2**63, "
    "the int64 limit; valid: a smaller statistics.headroom scope (particles x steps)")
FORMAT1_WEIGHT_MESSAGE = (
    "statistics item 'presence': the accumulator 'weight' could reach 1099511627776 particles "
    "x 1073741824 steps x 1 (multiplicity) x 7 (max term) = 8264141345021879123968 >= 2**63, "
    "the int64 limit; valid: a smaller statistics.headroom scope (particles x steps), or a "
    "larger statistics.weights.quantum")
AXIS_TEXT = ("an axis that bounds the steps per bin (window, age, every_steps), or a smaller "
             "statistics.headroom scope")


def _parse(section, config_dir="."):
    return parse_statistics(copy.deepcopy(section), Path(config_dir))


def _quantities(section=SECTION_3D, *, scope_steps=9000, three_d=True, **kw):
    return resolve_quantities(_parse(section), scope_steps=scope_steps, three_d=three_d, **kw)


def _scope(quantities):
    """The example scope of 2e7 particles x 9000 steps."""
    return dict(run_particles=10, run_steps=10, scope_particles=20_000_000, scope_steps=9000,
                quantities=quantities)


SCOPE = _scope(_quantities())


def _with_quantities(entries, variables=()):
    out = dict(SECTION_3D, quantities=entries)
    if variables:
        out["variables"] = list(variables)
    return out


def _refusal(accs, quantities):
    with pytest.raises(ValueError) as exc:
        check_headroom(accs, **_scope(quantities))
    return str(exc.value)


def _advised(msg):
    """``(key, quantum)`` of the advice ``statistics.quantities.<key>.quantum >= <q>``
    in the refusal ``msg``."""
    m = re.search(r"statistics\.quantities\.(\w+)\.quantum >= ([0-9.e+-]+)", msg)
    assert m is not None, msg
    return m.group(1), float(m.group(2))


def W(every=None, every_days=None):
    return WindowSpec("w", every=every, every_days=every_days)


# ---------------------------------------------------------------------------
# Quantities and their integer samples
# ---------------------------------------------------------------------------

def test_default_quanta():
    q = resolve_quantities(_parse(SECTION_3D), scope_steps=9000, three_d=True)
    assert (q["u"].quantum, q["u"].max, q["u"].i_max) == (1e-3, 6.0, 6000)
    assert (q["v"].quantum, q["v"].max, q["v"].i_max) == (1e-3, 6.0, 6000)
    assert (q["w"].quantum, q["w"].i_max) == (2e-6, 5000) and (q["z"].quantum, q["z"].i_max) == (2.0, 6000)
    assert (q["u_eddy"].quantum, q["u_eddy"].i_max) == (1e-3, 12000) and q["age"].i_max == 9000
    assert (q["v_eddy"].quantum, q["v_eddy"].max, q["v_eddy"].i_max) == (1e-3, 12.0, 12000)
    assert (q["age"].quantum, q["age"].max) == (1.0, 9000.0)
    assert {n: q[n].units for n in ("u", "v", "w", "z", "u_eddy", "v_eddy")} == {
        "u": "m s-1", "v": "m s-1", "w": "m s-1", "z": "m", "u_eddy": "m s-1",
        "v_eddy": "m s-1"}
    assert all(q[n].name == n for n in q)


def test_w_and_z_are_quantities_of_3d_runs_only():
    q = resolve_quantities(_parse(SECTION_3D), scope_steps=50, three_d=False)
    assert sorted(q) == ["age", "dx", "dy", "separation", "u", "u_eddy", "v", "v_eddy"]
    assert q["age"].i_max == 50


def test_integer_samples_round_half_to_even():
    I, finite, beyond = integer_samples(np.array([0.0005, 0.0015, 0.0025, -0.0005, np.nan, 6.0005, 6.0015]), Q_U)
    assert I.tolist() == [0, 2, 2, 0, 0, 6000, 0] and finite.tolist() == [1, 1, 1, 1, 0, 1, 1]
    assert beyond.tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert I.dtype == np.int64 and finite.dtype == bool and beyond.dtype == bool
    assert rounded(np.array([0.0015, -0.0025, 6.0015]), Q_U).tolist() == [2.0, -2.0, 6002.0]
    # negative values: ties to even, and the bound at -i_max
    I, finite, beyond = integer_samples(np.array([-0.0015, -0.0025, -6.0005, -6.0015]), Q_U)
    assert I.tolist() == [-2, -2, -6000, 0] and finite.all() and beyond.tolist() == [0, 0, 0, 1]


def test_a_tie_beyond_an_odd_bound_rounds_out_of_it():
    # i_max = 5: 5.5 rounds to 6 (even) and is beyond; 4.5 rounds to 4 within
    q = Quantity("t", None, 1.0, 5.0, 5)
    I, finite, beyond = integer_samples(np.array([5.5, -5.5, 4.5, -4.5, 5.0, -5.0]), q)
    assert I.tolist() == [0, 0, 4, -4, 5, -5] and finite.all()
    assert beyond.tolist() == [1, 1, 0, 0, 0, 0]


def test_a_sample_that_does_not_fit_int64_is_beyond():
    I, finite, beyond = integer_samples(np.array([1e20, -1e300, np.inf, -np.inf]), Q_U)
    assert I.tolist() == [0, 0, 0, 0] and finite.tolist() == [1, 1, 0, 0]
    assert beyond.tolist() == [1, 1, 0, 0]


def test_i_max_must_stay_below_2_to_53(tmp_path):
    section = _with_quantities({"thetao": {"quantum": 1e-18, "max": 50}}, ["thetao"])
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.thetao: .*must stay below "
                                         r"2\*\*53.*valid:"):
        resolve_quantities(_parse(section, tmp_path), scope_steps=9000, three_d=True)
    # the boundary: 2**53 - 1 passes, 2**53 is refused
    ok = _with_quantities({"thetao": {"quantum": 1.0, "max": float(2 ** 53 - 1)}}, ["thetao"])
    assert resolve_quantities(_parse(ok, tmp_path), scope_steps=9000,
                              three_d=True)["thetao"].i_max == 2 ** 53 - 1
    bad = _with_quantities({"thetao": {"quantum": 1.0, "max": float(2 ** 53)}}, ["thetao"])
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.thetao: "):
        resolve_quantities(_parse(bad, tmp_path), scope_steps=9000, three_d=True)
    # a built-in quantity and the eddy bound that follows it
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.w: "):
        _quantities(_with_quantities({"w": {"quantum": 1e-30}}))
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.v_eddy: "):
        _quantities(_with_quantities({"v_eddy": {"max": 1e40}}))


def test_a_bound_that_rounds_to_zero_is_refused():
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.thetao: .*rounds to 0.*"
                                         r"valid: max >= quantum"):
        _quantities(_with_quantities({"thetao": {"quantum": 1.0, "max": 0.4}}, ["thetao"]))


def test_u_and_v_quanta_are_separate():
    q = _quantities(_with_quantities({"u": {"quantum": 2e-3}}))
    assert (q["u"].quantum, q["u"].i_max) == (2e-3, 3000)
    assert (q["u_eddy"].quantum, q["u_eddy"].max, q["u_eddy"].i_max) == (2e-3, 12.0, 6000)
    assert (q["v"].quantum, q["v"].i_max) == (1e-3, 6000)
    assert (q["v_eddy"].quantum, q["v_eddy"].i_max) == (1e-3, 12000)


def test_eddy_bound_is_twice_the_component_unless_set():
    q = _quantities(_with_quantities({"u": {"max": 3.0}, "v_eddy": {"max": 1.5}}))
    assert (q["u"].max, q["u_eddy"].max, q["u_eddy"].i_max) == (3.0, 6.0, 6000)
    assert (q["v"].max, q["v_eddy"].max, q["v_eddy"].i_max) == (6.0, 1.5, 1500)


def test_variables_need_both_keys_to_be_quantities():
    section = _with_quantities({"thetao": {"quantum": 0.01, "max": 50},
                                "so": {"quantum": 0.01}}, ["thetao", "so", "pr"])
    q = _quantities(section, var_units={"thetao": "degC", "so": "psu"})
    assert (q["thetao"].quantum, q["thetao"].i_max, q["thetao"].units) == (0.01, 5000, "degC")
    assert "so" not in q and "pr" not in q


def _units_case():
    case = synth.case_2d(n_time=4)
    n_time, nn = case.ds.sizes["time"], case.mesh.n_nodes
    ds = case.ds.assign(
        thetao=(("time", "nod2"), np.zeros((n_time, nn)), {"units": "degC"}),
        so=(("time", "nod2"), np.zeros((n_time, nn))))
    return dataclasses.replace(case, ds=ds)


def _begin(stats, case, init, numerics, n_steps):
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=float(numerics.dt), direction=1, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0)


def test_variable_units_reach_the_quantities(tmp_path):
    case = _units_case()
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = make_state(np.array([4.0, 5.0]), np.array([4.0, 5.0]))
    section = _with_quantities({"thetao": {"quantum": 0.01, "max": 50},
                                "so": {"quantum": 0.01, "max": 50}}, ["thetao", "so"])
    stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=3,
                            numerics=numerics)
    assert dict(stats.variable_units) == {"thetao": "degC"}
    _begin(stats, case, init, numerics, 3)
    q = stats.plan.quantities
    assert q["thetao"].units == "degC" and q["so"].units is None
    assert dict(stats.plan.variable_units) == {"thetao": "degC"}
    assert dict(stats.ctx.variable_units) == {"thetao": "degC"}
    assert stats.ctx.quantities["thetao"] == q["thetao"]
    assert stats.plan.beyond_max == stats.ctx.beyond_max == "refuse"


# ---------------------------------------------------------------------------
# The plan hands the quantities to the items and to the headroom check
# ---------------------------------------------------------------------------

@register_item("test_quantity_probe")
class _QuantityProbe(Statistic):
    """Records what ``accumulators_for`` got and what it had at ``start``."""

    def __init__(self, spec, inputs):
        super().__init__(spec, inputs)
        self.got = None
        self.at_start = None
        self.ctx = None

    def shapes(self, *, windows, cohort_table, three_d, track_reason):
        return {"calls": ((), ())}

    def accumulators(self, weight_term: int = 1):
        return [Accumulator("calls", 1, 1)]

    def accumulators_for(self, weight_term, clock, scope_steps, quantities):
        self.got = {"weight_term": weight_term, "clock": clock, "scope_steps": scope_steps,
                    "quantities": dict(quantities)}
        out = self.accumulators(weight_term)
        if "u" in quantities and self.spec.options.get("square_of_u"):
            out.append(Accumulator("sum_u__u", 1, quantities["u"].i_max ** 2,
                                   quantities=("u", "u")))
        return out

    def start(self, ctx, state_in):
        self.ctx = ctx
        self.at_start = self.got

    def update(self, view):
        pass

    def commit(self):
        return {"calls": DenseArray(np.zeros((), dtype=np.int64), ())}


def _probe_set(tmp_path, section, *, options=None, n_particles=2, planned_steps=4):
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    parsed = dataclasses.replace(_parse(section, tmp_path), items=(
        ItemSpec(name="probe", type="test_quantity_probe", options=dict(options or {})),))
    stats = synth.stats_for(parsed, case, tmp_path, n_particles=n_particles,
                            planned_steps=planned_steps, numerics=numerics)
    init = make_state(np.linspace(4.0, 5.0, n_particles), np.linspace(4.0, 5.0, n_particles))
    return stats, case, init, numerics


def test_plan_hands_the_quantities_to_the_items(tmp_path):
    stats, case, init, numerics = _probe_set(tmp_path, dict(SECTION_3D, beyond_max="count"))
    _begin(stats, case, init, numerics, 4)
    probe = stats.item("probe")
    got = probe.at_start                                 # recorded before start()
    assert got is not None and got["scope_steps"] == 4 and got["weight_term"] == 1
    assert got["clock"] is stats.plan.clock
    q = got["quantities"]
    assert sorted(q) == ["age", "dx", "dy", "separation", "u", "u_eddy", "v", "v_eddy"]          # a 2-D run
    assert q["age"].i_max == 4 and q["u"] == Q_U
    assert q == dict(stats.plan.quantities) == dict(probe.ctx.quantities)
    assert stats.plan.beyond_max == probe.ctx.beyond_max == "count"


def test_original_plan_resolves_no_quantity(tmp_path):
    stats, case, init, numerics = _probe_set(tmp_path, SECTION_3D)
    _begin(stats, case, init, numerics, 4)
    assert stats.item("probe").at_start["quantities"] == {}
    assert dict(stats.plan.quantities) == {} and dict(stats.ctx.quantities) == {}


def test_plan_headroom_refusal_names_the_quantum(tmp_path):
    section = dict(SECTION_3D, beyond_max="count",
                   headroom={"particles": 10 ** 9, "steps": 9000})
    stats, case, init, numerics = _probe_set(tmp_path, section, options={"square_of_u": True})
    with pytest.raises(ValueError, match=r"statistics item 'probe'.*'sum_u__u'.*"
                                         r"statistics\.quantities\.u\.quantum >= 0\.006, "):
        _begin(stats, case, init, numerics, 4)


# ---------------------------------------------------------------------------
# Step bounds and the headroom check
# ---------------------------------------------------------------------------

#: A calendar axis of whole seconds.
CAL_AXIS = dict(units="seconds since 2000-01-01 00:00:00", calendar="proleptic_gregorian")


def _clk(dt, t_g0=0.0, **axis):
    return StatsClock(t_g0=t_g0, dt=dt, direction=1, **(axis or CAL_AXIS))


def test_step_bounds():
    assert window_step_bound(W("1D"), _clk(3600.0)) == 25
    assert window_step_bound(W("1M"), _clk(3600.0)) == 745
    assert window_step_bound(W(every_days=10), _clk(3600.0)) == 241
    assert window_step_bound(W("1D"), _clk(7 * 3600.0)) == 5     # steps starting -7, 0, 7, 14, 21 h
    assert every_steps_bound(9000, 6) == 1501
    assert every_steps_bound(9001, 6) == 1502 and every_steps_bound(10, 1) == 11
    assert age_step_bound(AgeBins(1.0, 10.0), 3600.0) == 25
    assert age_step_bound(AgeBins(10.0, 400.0), 3600.0) == 241
    # times that are not whole seconds, a whole number of steps per bin: one more
    assert age_step_bound(AgeBins(1 / 7, 10 / 7), 86400 / 49) == 9
    assert window_step_bound(W(every_days=1e300), _clk(1e-300)) == 2 ** 63   # no finite ratio


def test_window_step_bound_needs_whole_second_times_and_edges():
    # a whole W / dt: one more unless t_g0 and the window edges are whole seconds
    half = dict(units="seconds since 2000-01-01 00:00:00.5", calendar="proleptic_gregorian")
    origin = WindowSpec("w", every_days=1, origin="2000-01-03")
    assert window_step_bound(W(every_days=1), _clk(3600.0, 7200.0)) == 25
    assert window_step_bound(W(every_days=1), _clk(3600.0, 0.5)) == 26
    assert window_step_bound(W("1D"), _clk(3600.0, 0.5)) == 26
    assert window_step_bound(W("1D"), _clk(3600.0, 0.0, **half)) == 26     # midnight at -0.5 s
    assert window_step_bound(W("1M"), _clk(3600.0, 0.0, **half)) == 746
    assert window_step_bound(origin, _clk(3600.0)) == 25
    assert window_step_bound(origin, _clk(3600.0, 0.0, **half)) == 26     # origin 172799.5 s
    # W / dt not a whole number: ceil + 1 either way
    assert window_step_bound(W(every_days=1), _clk(7 * 3600.0, 0.5)) == 5
    with pytest.raises(ValueError, match=r"^statistics\.windows\.w\.origin: an ISO origin"):
        window_step_bound(origin, StatsClock(t_g0=0.0, dt=3600.0, direction=1))


def test_step_bound_covers_a_time_that_changes_its_exponent():
    # t_g0 = 2**30 - 216000 s + 2**-23 s: from step 60 on the times reach 2**30
    # and lose the last bit (to even: down), so the start of step 72 falls
    # just before the edge of day 3; day 2 meets steps 47 ... 72, 26 steps
    t0 = 2.0 ** 30 - 216000.0 + 2.0 ** -23
    clk = StatsClock(t_g0=t0, dt=3600.0, direction=1)
    spec = WindowSpec("w", every_days=1)
    g = np.arange(120, dtype=np.int64)
    w = resolve_windows(spec, clk, 0, 119)
    lo, hi = w.index(clk.time(g, 0.0)), w.index(clk.time(g, 1.0))
    meeting = [int(k) for k in g if lo[k] <= 2 <= hi[k]]
    assert meeting == list(range(47, 73))
    assert window_step_bound(spec, clk) >= len(meeting)


def _bin_counts(lo, hi):
    """The most steps per bin whose end lies in it, and the most steps that
    meet it at some fraction, from the bin index of each step's start
    (``lo``) and end (``hi``); the index is monotone in time."""
    a, b = np.minimum(lo, hi), np.maximum(lo, hi)
    ends = hi[hi >= 0]
    step_end = int(np.bincount(ends).max()) if ends.size else 0
    ok = b >= 0
    a, b = np.maximum(a[ok], 0), b[ok]
    meet = np.zeros(int(b.max()) + 2, dtype=np.int64)
    np.add.at(meet, a, 1)
    np.add.at(meet, b + 1, -1)
    return step_end, int(np.cumsum(meet).max())


def test_step_bound_covers_step_ends_rounded_into_one_age_bin():
    # every_days = 1/7 and dt = W / 7 in float64: the ratio rounds to
    # 6.999999999999999, and the rounding of the ages puts eight step ends
    # into age bin 90 (steps 629 ... 636)
    ed, dt = 1.0 / 7.0, 1763.265306122449
    bins = AgeBins(ed, ed * 500)
    g = np.arange(2000, dtype=np.int64)
    end = bins.index(age_seconds(g, 1.0, 0, dt))
    start = bins.index(age_seconds(g, 0.0, 0, dt))
    step_end, meet = _bin_counts(start, end)
    assert step_end == 8
    assert age_step_bound(bins, dt) >= max(step_end, meet)


def test_step_bound_covers_mid_step_events_in_a_window():
    # dt = 7 h: the steps starting at -7, 0, 7, 14 and 21 h of a day all meet
    # it (the first at its end, 00:00)
    clk = StatsClock(t_g0=86400.0 - 7 * 3600.0 + 1.0, dt=7 * 3600.0, direction=1,
                     units="seconds since 2000-01-01 00:00:00", calendar="proleptic_gregorian")
    spec = WindowSpec("daily", every="1D")
    w = resolve_windows(spec, clk, 0, 10)
    day = int(np.flatnonzero(w.keys == 20000102)[0])
    g = np.arange(11)
    lo, hi = w.index(clk.time(g, 0.0)), w.index(clk.time(g, 1.0))
    meeting = [int(k) for k in g if lo[k] <= day <= hi[k]]
    assert meeting == [0, 1, 2, 3, 4]
    assert window_step_bound(spec, clk) >= len(meeting)


@pytest.mark.parametrize("days", [1 / 7, 1 / 3, 0.07, 1.0])
def test_step_bound_holds_on_the_clock(days):
    # step ends and mid-step events, age bins and fixed windows, whole and
    # fractional seconds, bins of a whole number of steps among them
    width = days * 86400.0
    for dt in (width / 7, width / 24, width / 1, width * 0.37, 864.0, 3600.0, 25200.0):
        n = int(min(3000, max(60, 40 * width / dt)))
        g = np.arange(n, dtype=np.int64)
        bins = AgeBins(days, days * 10 ** 6)
        for r in (0, 123457):
            counts = _bin_counts(bins.index(age_seconds(g + r, 0.0, r, dt)),
                                 bins.index(age_seconds(g + r, 1.0, r, dt)))
            assert max(counts) <= age_step_bound(bins, dt), (days, dt, r, counts)
        spec = WindowSpec("w", every_days=days)
        for direction in (1, -1):
            # the last start: times that reach 2**30 (in the run's direction) mid-run
            for t0 in (0.0, 1e9 + 0.37, direction * (2.0 ** 30 - (n // 2) * dt + 2.0 ** -23)):
                clk = StatsClock(t_g0=t0, dt=dt, direction=direction)
                w = resolve_windows(spec, clk, 0, n - 1)
                counts = _bin_counts(w.index(clk.time(g, 0.0)), w.index(clk.time(g, 1.0)))
                assert max(counts) <= window_step_bound(spec, clk), (days, dt, t0, counts)


def test_square_of_u_passes_at_the_example_scope():          # 2e7 x 9000 x 6000**2 = 6.48e18 < 2**63
    check_headroom([("m", Accumulator("sum_u__u", 1, 6000 ** 2, quantities=("u", "u")))], **SCOPE)


def test_eddy_square_needs_an_axis_and_the_refusal_names_a_passing_quantum():
    acc = Accumulator("sum_u_eddy__u_eddy", 1, 12000 ** 2, quantities=("u_eddy", "u_eddy"))
    with pytest.raises(ValueError, match=r"statistics item 'm'.*sum_u_eddy__u_eddy.*quantum >= ") as e:
        check_headroom([("m", acc)], **SCOPE)                 # 2.59e19 >= 2**63
    q = float(re.search(r"quantum >= ([0-9.e+-]+)", str(e.value)).group(1))
    check_headroom([("m", Accumulator("x", 1, int(np.rint(12.0 / q)) ** 2))], **SCOPE)      # passes with it
    check_headroom([("m", dataclasses.replace(acc, step_bound=25))], **SCOPE)               # a daily window
    check_headroom([("m", dataclasses.replace(acc, step_bound=1501))], **SCOPE)             # every_steps: 6
    assert str(e.value).endswith("valid: statistics.quantities.u.quantum >= 0.002, " + AXIS_TEXT)


def test_step_bound_never_exceeds_the_scope():
    check_headroom([("m", Accumulator("a", 1, 2 ** 40, step_bound=10 ** 9))], run_particles=10, run_steps=10,
                   scope_particles=10, scope_steps=10)        # min(1e9, 10) steps


def test_step_bound_enters_the_product():
    # 2**40 particles x 2**20 steps x 2**3 = 2**63: refused; a step bound of 2**19 passes
    acc = Accumulator("count", 8, 1, step_bound=2 ** 20)
    with pytest.raises(ValueError) as e:
        check_headroom([("fe", acc)], run_particles=1, run_steps=1, scope_particles=2 ** 40,
                       scope_steps=2 ** 30)
    msg = str(e.value)
    assert msg.startswith("statistics item 'fe': the accumulator 'count' could reach "
                          "1099511627776 particles x 1048576 steps"), msg
    assert msg.endswith("valid: " + AXIS_TEXT) and "quantum >=" not in msg, msg
    check_headroom([("fe", dataclasses.replace(acc, step_bound=2 ** 19))], run_particles=1,
                   run_steps=1, scope_particles=2 ** 40, scope_steps=2 ** 30)


def test_quantum_advice_names_a_key_the_parser_accepts(tmp_path):
    # the square of an eddy velocity: the advice names u, whose quantum u_eddy takes
    q = _quantities()
    acc = Accumulator("sum_u_eddy__u_eddy", 1, q["u_eddy"].i_max ** 2,
                      quantities=("u_eddy", "u_eddy"))
    msg = _refusal([("m", acc)], q)
    assert AXIS_TEXT in msg, msg
    key, value = _advised(msg)
    q2 = _quantities(_with_quantities({key: {"quantum": value}}))   # the parser accepts it
    assert key == "u" and "statistics.quantities.u.quantum >= " in msg, msg
    check_headroom([("m", Accumulator("sum_u_eddy__u_eddy", 1, q2["u_eddy"].i_max ** 2,
                                      quantities=("u_eddy", "u_eddy")))], **_scope(q2))
    # the smallest such multiple: one quantum less is still refused
    k = int(round(value / q["u"].quantum))
    q3 = _quantities(_with_quantities({"u": {"quantum": q["u"].quantum * (k - 1)}}))
    _refusal([("m", Accumulator("sum_u_eddy__u_eddy", 1, q3["u_eddy"].i_max ** 2,
                                quantities=("u_eddy", "u_eddy")))], q3)

    # a scalar of statistics.variables, squared
    entries = {"thetao": {"quantum": 1e-6, "max": 50}}
    q = _quantities(_with_quantities(entries, ["thetao"]))
    acc = Accumulator("sum_thetao__thetao", 1, q["thetao"].i_max ** 2,
                      quantities=("thetao", "thetao"))
    msg = _refusal([("m", acc)], q)
    assert "statistics.quantities.thetao.quantum >= " in msg, msg
    key, value = _advised(msg)
    q2 = _quantities(_with_quantities({"thetao": {"quantum": value, "max": 50}}, ["thetao"]))
    check_headroom([("m", dataclasses.replace(acc, max_term=q2["thetao"].i_max ** 2))],
                   **_scope(q2))

    # a product with age: the advice names the other quantity, which enters once
    q = _quantities()
    acc = Accumulator("sum_age__u", 1, q["age"].i_max * q["u"].i_max, quantities=("age", "u"))
    key, value = _advised(_refusal([("m", acc)], q))
    assert key == "u"
    q2 = _quantities(_with_quantities({"u": {"quantum": value}}))
    check_headroom([("m", dataclasses.replace(acc, max_term=q2["age"].i_max * q2["u"].i_max))],
                   **_scope(q2))

    # age alone and an array without quantities: no quantum advice
    acc = Accumulator("sum_age__age", 1, q["age"].i_max ** 2, quantities=("age", "age"))
    msg = _refusal([("m", acc)], q)
    assert "quantum >=" not in msg and msg.endswith("valid: " + AXIS_TEXT), msg
    acc = Accumulator("count", 2 ** 40, 1, step_bound=25)
    msg = _refusal([("fe", acc)], q)
    assert "quantum >=" not in msg and msg.endswith("valid: " + AXIS_TEXT), msg


def test_format1_refusal_text_is_unchanged():
    with pytest.raises(ValueError) as e:
        check_headroom([("presence", Accumulator("count", 1, 1))], run_particles=1, run_steps=1,
                       scope_particles=2 ** 40, scope_steps=2 ** 30)
    assert str(e.value) == FORMAT1_MESSAGE                    # pasted from the original check
    with pytest.raises(ValueError) as e:
        check_headroom([("presence", Accumulator("weight", 1, 7))], run_particles=1,
                       run_steps=1, scope_particles=2 ** 40, scope_steps=2 ** 30,
                       quantities=_quantities())
    assert str(e.value) == FORMAT1_WEIGHT_MESSAGE


def test_accumulator_step_bound_and_quantities_are_checked():
    with pytest.raises(ValueError, match="step_bound"):
        Accumulator("a", 1, 1, step_bound=0)
    with pytest.raises(ValueError, match="step_bound"):
        Accumulator("a", 1, 1, step_bound=2.5)
    with pytest.raises(ValueError, match="quantities"):
        Accumulator("a", 1, 1, quantities="u")
    acc = Accumulator("a", 1, 1, step_bound=np.int64(7), quantities=["u", "v"])
    assert acc.step_bound == 7 and type(acc.step_bound) is int and acc.quantities == ("u", "v")
    assert Accumulator("count", 2, 1) == Accumulator("count", 2, 1, step_bound=None,
                                                     quantities=())


def _advice_or_none(msg):
    m = re.search(r"statistics\.quantities\.(\w+)\.quantum >= ([0-9.e+-]+)", msg)
    return None if m is None else (m.group(1), float(m.group(2)))


@pytest.mark.parametrize("entries, square", [
    ({"u_eddy": {"max": 1.5}}, "u"),          # u_eddy reaches a bound of 0 first
    ({"u_eddy": {"max": 20.0}}, "u_eddy"),    # u reaches a bound of 0 first
    ({"u": {"quantum": 7.0}}, "u_eddy"),      # u at a bound of 1 already
])
def test_quantum_advice_respects_the_companion_quantity(entries, square):
    # the advised quantum of u also sets the quantum of u_eddy (and back):
    # the advice, when there is one, is a quantum the run accepts
    q = _quantities(_with_quantities(entries), scope_steps=100, three_d=False)
    acc = Accumulator(f"sum_{square}__{square}", 1, q[square].i_max ** 2,
                      quantities=(square, square))
    scope = dict(run_particles=1, run_steps=1, scope_particles=INT64_BOUND // 2, scope_steps=1)
    with pytest.raises(ValueError) as e:
        check_headroom([("m", acc)], quantities=q, **scope)
    advice = _advice_or_none(str(e.value))
    if advice is not None:
        key, value = advice
        q2 = _quantities(_with_quantities(dict(entries, **{key: {"quantum": value}})),
                         scope_steps=100, three_d=False)
        check_headroom([("m", Accumulator(acc.name, 1, q2[square].i_max ** 2,
                                          quantities=acc.quantities))], quantities=q2, **scope)


def test_quantum_advice_under_a_companion_bound_is_accepted():
    # u_eddy max 1.5 caps the quantum of u at 3.0; at this scope 0.632 passes
    entries = {"u_eddy": {"max": 1.5}}
    q = _quantities(_with_quantities(entries), scope_steps=100, three_d=False)
    acc = Accumulator("sum_u__u", 1, q["u"].i_max ** 2, quantities=("u", "u"))
    scope = dict(run_particles=1, run_steps=1, scope_particles=2 ** 63 // 100, scope_steps=1)
    with pytest.raises(ValueError) as e:
        check_headroom([("m", acc)], quantities=q, **scope)
    key, value = _advised(str(e.value))
    assert key == "u" and value <= 3.0, (key, value)
    q2 = _quantities(_with_quantities(dict(entries, u={"quantum": value})), scope_steps=100,
                     three_d=False)
    assert q2["u_eddy"].i_max >= 1
    check_headroom([("m", Accumulator("sum_u__u", 1, q2["u"].i_max ** 2,
                                      quantities=("u", "u")))], quantities=q2, **scope)


def test_an_unset_unused_eddy_bound_is_left_out(tmp_path):
    # u at quantum 1e-15: i_max 6e15 < 2**53, but u_eddy's default bound
    # (12 / 1e-15) is not; no item uses u_eddy and the section does not set it
    section = {"quantities": {"u": {"quantum": 1e-15}},
               "items": [{"name": "m", "type": "sums", "by": [], "quantities": ["u"]}]}
    q = resolve_quantities(_parse(section, tmp_path), scope_steps=10, three_d=False)
    assert q["u"].i_max == 6 * 10 ** 15 and "u_eddy" not in q and q["v_eddy"].i_max == 12000
    # set in the section, or listed by an item: refused for its bound
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.u_eddy: .*2\*\*53"):
        resolve_quantities(_parse(dict(section, quantities={"u": {"quantum": 1e-15},
                                                            "u_eddy": {"max": 12.0}}), tmp_path),
                           scope_steps=10, three_d=False)
    used = dataclasses.replace(_parse(section, tmp_path), items=(
        ItemSpec(name="m", type="sums", options={"quantities": ("u", "u_eddy")}),))
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.u_eddy: .*2\*\*53"):
        resolve_quantities(used, scope_steps=10, three_d=False)


def test_every_item_path_to_an_eddy_quantity_lists_it_in_quantities(tmp_path):
    # an item reads u_eddy only as a sums quantity: products name listed
    # quantities, a reference needs an eddy quantity listed, log_properties
    # take no eddy quantity; listed (with a reference and a product), it is
    # resolved and refused for its bound
    grids = {"ll": {"lonlat": {"lon": [0.0, 4.0, 1.0], "lat": [0.0, 2.0, 1.0]}}}
    refs = {"eul": {"grid": "ll", "file": str(tmp_path / "ref.nc"), "u": "uo", "v": "vo"}}
    base = {"grids": grids, "references": refs, "quantities": {"u": {"quantum": 1e-15}}}
    sums = {"name": "m", "type": "sums", "by": [], "quantities": ["u"]}
    with pytest.raises(ValueError, match=r"products\[0\]: 'u_eddy' is not in quantities"):
        _parse(dict(base, items=[dict(sums, products=[["u_eddy", "u_eddy"]])]), tmp_path)
    with pytest.raises(ValueError, match=r"reference: reference is given but neither u_eddy "):
        _parse(dict(base, items=[dict(sums, reference="eul")]), tmp_path)
    with pytest.raises(ValueError, match=r"log_properties: unknown property 'u_eddy'"):
        _parse(dict(base, items=[{"name": "c", "type": "horizon_crossings", "by": [],
                                  "depth": 100.0, "log": True,
                                  "log_properties": ["u_eddy"]}]), tmp_path)
    eddy = dict(sums, quantities=["u", "u_eddy"], products=[["u_eddy", "u_eddy"]],
                reference="eul")
    cfg = _parse(dict(base, items=[eddy]), tmp_path)
    with pytest.raises(ValueError, match=r"^statistics\.quantities\.u_eddy: .*2\*\*53"):
        resolve_quantities(cfg, scope_steps=10, three_d=False)


def test_new_branch_names_the_weights_quantum_for_a_weight_term():
    weights = ", or a larger statistics.weights.quantum"
    # a step-bounded weight twin (max term = the weight term)
    msg = _refusal([("fe", Accumulator("weight", 1, 10 ** 12, step_bound=25))], None)
    assert msg.endswith("valid: " + AXIS_TEXT + weights), msg
    # a weighted sum of u: the max term is i_max(u) x a weight term of 1e9
    q = _quantities()
    msg = _refusal([("m", Accumulator("wsum_u", 1, q["u"].i_max * 10 ** 9,
                                      quantities=("u",)))], q)
    assert msg.endswith("valid: " + AXIS_TEXT + weights), msg
    # no weight term: not named
    msg = _refusal([("fe", Accumulator("count", 2 ** 40, 1, step_bound=25))], q)
    assert msg.endswith("valid: " + AXIS_TEXT) and "weights" not in msg, msg
