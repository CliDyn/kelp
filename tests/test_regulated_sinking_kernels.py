"""The kernels of the regulated-sinking module: the relaxation and the logistic law of the sinking
index, the sinking velocity and the two counters.

The laws advance the index exactly for a nitrate concentration (DIN) constant over the step, so the
expected values are closed forms, written-out numbers of the reference calculation, or the NumPy
transcription of ``tests/_biofouling_reference.py``; none comes from the code under test.  Every
test but the last runs the host form (Python scalars) and the compiled form.

The defaults: ``w_min = 0``, ``w_max = 1.1`` m/d, ``tau = 25`` h, ``K_N = 1.95`` and
``n_dep = 0.5`` mmol m-3, ``tau_r = 1`` d, ``s_floor = 1/101`` (Richardson and Cullen 1995).

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.api import ops
from kelp.modules import regulated_sinking
from kelp.modules.regulated_sinking import rs_logistic, rs_relax, rs_w_term
from tests import _biofouling_reference as ref

DAY = 86400.0
HOUR = 3600.0
P = {"w_min": 0.0, "w_max": 1.1 / DAY, "k_n": 1.95, "tau": 25.0 * HOUR, "n_dep": 0.5,
     "tau_r": DAY, "s_floor": 1.0 / 101.0}
#: the index at equilibrium with DIN = 10 mmol m-3
S_REPLETE = 1.95 / 11.95
#: law parameters all away from the defaults
P_OTHER = {"k_n": 0.8, "tau": 12.0 * HOUR, "n_dep": 1.2, "tau_r": 2.0 * DAY, "s_floor": 0.05}
LAWS = ("relax", "logistic")


def _relax_rows(dt, dz, s, n_bad, n_cross, din, ok, w_min, w_max, din_f, fraction, c, out):
    for i in range(len(s)):
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = rs_relax(
            dt[i], dz[i], s[i], n_bad[i], n_cross[i], din[i], ok[i], w_min[i], w_max[i], c[0], c[1],
            din_f, fraction)


def _logistic_rows(dt, dz, s, n_bad, n_cross, din, ok, w_min, w_max, din_f, fraction, c, out):
    for i in range(len(s)):
        out[i, 0], out[i, 1], out[i, 2], out[i, 3] = rs_logistic(
            dt[i], dz[i], s[i], n_bad[i], n_cross[i], din[i], ok[i], w_min[i], w_max[i], c[0], c[2],
            c[3], c[4], din_f, fraction)


def _w_term(w, time_dir):
    return rs_w_term(w, time_dir)


@pytest.fixture(params=["host", "compiled"])
def step(request):
    """``step(law, s, din, dt, ...)`` -> ``(s, w, invalid, crossings)`` as arrays, through the host
    or the compiled kernel; a DIN of NaN is passed as the driver passes it, ``(0, flag 0)``."""
    rows = {"relax": _relax_rows, "logistic": _logistic_rows}
    w_term = _w_term
    if request.param == "compiled":
        from numba import njit
        from kelp.backends.numba.ops_numba import register_physics_modules
        register_physics_modules(("kelp.modules.regulated_sinking",))
        rows = {law: njit(fn) for law, fn in rows.items()}
        w_term = njit(_w_term)

    def call(law, s, din, dt, *, p=P, din_f=1.0, dz=1e3, fraction=0.5, n_bad=0, n_cross=0):
        s, din, dt, dz, w_min, w_max = np.broadcast_arrays(
            *(np.atleast_1d(np.asarray(x, dtype=np.float64))
              for x in (s, din, dt, dz, p["w_min"], p["w_max"])))
        ok = np.isfinite(din)
        out = np.empty((s.size, 4))
        columns = [np.array(x, dtype=np.float64) for x in
                   (dt, dz, s, np.full(s.size, n_bad), np.full(s.size, n_cross),
                    np.where(ok, din, 0.0), ok, w_min, w_max)]
        if request.param == "host":
            columns = [x.tolist() for x in columns]
        rows[law](*columns, float(din_f), float(fraction),
                  (p["tau"], p["k_n"], p["n_dep"], p["tau_r"], p["s_floor"]), out)
        return out[:, 0], out[:, 1], out[:, 2], out[:, 3]

    return SimpleNamespace(call=call, w_term=w_term)


def _march(step, law, s0, din, dt, n):
    """The index at the step ends ``0 .. n`` and the velocity after each step."""
    s, w = [s0], []
    for _ in range(n):
        out = step.call(law, s[-1], din, dt)
        s.append(float(out[0][0]))
        w.append(float(out[1][0]))
    return np.array(s), np.array(w)


def test_relax_closed_form(step):
    """Nitrate runs out at t = 0: the index of the hourly steps is ``1 + (s0 - 1)·exp(-t/tau)`` and
    the velocity has the expected values after 1, 2, 5 and 10 days; back in replete water the
    index returns as ``s_eq + (1 - s_eq)·exp(-t/tau)``.

    Mutant: the relaxation with ``exp(-dt/(2·tau))`` -> red."""
    # the start of the run is the equilibrium with DIN = 10: one step of 1e9 s reaches it
    assert round(float(step.call("relax", 0.5, 10.0, 1e9)[0][0]), 5) == 0.16318
    s, w = _march(step, "relax", S_REPLETE, 0.0, HOUR, 240)
    t = np.arange(s.size) * HOUR
    assert np.max(np.abs(s - (1.0 + (S_REPLETE - 1.0) * np.exp(-t / P["tau"])))) <= 4.45e-16
    assert [round(float(w[24 * d - 1]) * DAY, 6) for d in (1, 2, 5, 10)] == [
        0.747546, 0.965048, 1.092425, 1.099938]
    s, _ = _march(step, "relax", 1.0, 10.0, HOUR, 120)
    t = np.arange(s.size) * HOUR
    assert np.max(np.abs(s - (S_REPLETE + (1.0 - S_REPLETE) * np.exp(-t / P["tau"])))) <= 6.67e-16


def test_logistic(step):
    """From the floor in depleted water the index follows ``1/(1 + 100·exp(-t/T_s))`` (Richardson
    and Cullen 1995, Eq. 3): 10 % at 60.199 h, 50 % at 115.129 h, 0.1086 at ``2.5·T_s``, so the
    first hourly steps at or above 10 % and 50 % are 61 and 116.  In replete water it decays to
    the floor with ``tau_r``; an index of 0 starts from the floor, bit for bit.

    Mutant: the floor of the logistic law removed -> red (an index of 0 divides by zero)."""
    for hours, value in ((60.199, 0.1), (115.129, 0.5), (2.5 * 25.0, 0.1086)):
        # one step of that length from the floor
        s = step.call("logistic", P["s_floor"], 0.0, hours * HOUR)[0][0]
        assert s == pytest.approx(value, abs=5.1e-5 if value == 0.1086 else 1e-5)
    s, _ = _march(step, "logistic", P["s_floor"], 0.0, HOUR, 200)
    assert (int(np.argmax(s >= 0.1)), int(np.argmax(s >= 0.5))) == (61, 116)
    closed = [1.0 / (1.0 + 100.0 * math.exp(-k * HOUR / P["tau"])) for k in range(s.size)]
    assert np.max(np.abs(s - np.array(closed))) <= 1.34e-15

    s, _ = _march(step, "logistic", 0.6, 5.0, HOUR, 24)
    assert round(float(s[-1]), 9) == 0.226986284

    from_zero, _ = _march(step, "logistic", 0.0, 0.0, HOUR, 24)
    from_floor, _ = _march(step, "logistic", P["s_floor"], 0.0, HOUR, 24)
    assert np.array_equal(from_zero[1:], from_floor[1:])
    assert round(float(from_zero[-1]), 9) == 0.02545223


@pytest.mark.parametrize("law, value, counts", [
    ("relax", 0.9828051189239274, (1, 4 * 24, 4 * 96)),
    ("logistic", 0.9208320150508077, (4, 4 * 24, 4 * 144))])
def test_step_independence(step, law, value, counts):
    """Four days without nitrate from ``s = 0.2`` give the same index within 1e-15: for ``relax``
    in one step, in hourly and in quarter-hour steps, for ``logistic`` in steps of a day, of an
    hour and of 600 s.

    Mutants: an explicit Euler step of either law; ``exp(-dt/(2·tau))`` -> red."""
    ends = [float(_march(step, law, 0.2, 0.0, 4.0 * DAY / n, n)[0][-1]) for n in counts]
    assert max(ends) - min(ends) <= 1e-15
    assert max(abs(e - value) for e in ends) <= 1e-15


def test_rows(step):
    """Single rows: the depletion threshold, a negative DIN, the velocity at an index, the DIN
    factor, a missing DIN and the two counters.

    Mutants: ``k_n/(k_n + din)`` without the clip; depleted at ``d <= n_dep``; the validity flag
    ignored; ``w = w_max·s``; the DIN factor dropped; a crossing at ``>=``; a counter not added to
    its input; the crossing counted only with a valid DIN; the layer fraction or the layer
    thickness replaced by a constant in the crossing threshold -> red."""
    # DIN exactly at n_dep is replete, just below it depleted
    n_dep = P["n_dep"]
    assert step.call("logistic", 0.3, n_dep, HOUR)[0][0] < 0.3
    assert step.call("logistic", 0.3, np.nextafter(n_dep, 0.0), HOUR)[0][0] > 0.3

    # a negative DIN is depletion: the target is 1
    assert step.call("relax", 1.0, -0.5, HOUR)[0][0] == 1.0
    assert step.call("relax", 0.3, -0.5, HOUR)[0][0] == step.call("relax", 0.3, 0.0, HOUR)[0][0]

    # the velocity between w_min and w_max (a missing DIN holds the index)
    for law in LAWS:
        w = step.call(law, 0.5, np.nan, HOUR, p={**P, "w_min": 1e-5, "w_max": 3e-5})[1][0]
        assert w == pytest.approx(2e-5, rel=1e-14, abs=0.0)
        w = step.call(law, 0.3, np.nan, HOUR)[1][0]
        assert w * DAY == pytest.approx(0.33, rel=1e-14, abs=0.0)
        w = step.call(law, 0.3, np.nan, HOUR, p={**P, "w_min": -2.0 / DAY})[1][0]
        assert w * DAY == pytest.approx(-1.07, rel=1e-14, abs=0.0)

    # 0.010 mol m-3 with the factor 1000 is 10 mmol m-3; the threshold is in mmol m-3 too
    for law in LAWS:
        assert step.call(law, 0.3, 0.010, HOUR, din_f=1000.0)[0][0] == pytest.approx(
            step.call(law, 0.3, 10.0, HOUR)[0][0], rel=1e-14, abs=0.0)

    # a missing DIN: the index held bit for bit and the step counted
    for law in LAWS:
        s, _, invalid, _ = step.call(law, [0.3, 0.0, 1.0], [np.nan, np.nan, 0.0], HOUR, n_bad=7)
        assert s.tolist() == [0.3, 0.0, 1.0]
        assert invalid.tolist() == [8.0, 8.0, 7.0]

    # five particles moving 3.2, 16, 0.32, 6.4 and 2.5 m in a step of 320 s in a layer of 5 m,
    # the second without a DIN sample: one invalid sample, three crossings of half the layer
    # (exactly half is none)
    speed = np.array([0.01, 0.05, 0.001, 0.02, 0.0078125])
    din = [1.0, np.nan, 1.0, 1.0, 1.0]
    for law in LAWS:
        for sign in (1.0, -1.0):
            _, w, invalid, crossed = step.call(law, 0.4, din, 320.0, dz=5.0, n_cross=2,
                                               p={**P, "w_min": sign * speed, "w_max": sign * speed})
            assert np.array_equal(w, sign * speed)
            assert (invalid.sum(), (crossed - 2.0).sum()) == (1.0, 3.0)
            assert crossed.tolist() == [3.0, 3.0, 2.0, 3.0, 2.0]
            # another layer and fraction, a threshold of 3 m: the same three cross
            crossed = step.call(law, 0.4, din, 320.0, dz=10.0, fraction=0.3, n_cross=2,
                                p={**P, "w_min": sign * speed, "w_max": sign * speed})[3]
            assert crossed.tolist() == [3.0, 3.0, 2.0, 3.0, 2.0]

    assert [step.w_term(2e-5, d) for d in (1.0, -1.0)] == [2e-5, -2e-5]


@pytest.mark.parametrize("law_p, w_min_range", [(P, (0.0, 0.5)), (P_OTHER, (-2.0, 0.5))],
                         ids=["default", "other"])
@pytest.mark.parametrize("law", LAWS)
def test_conformance(step, law, law_p, w_min_range):
    """10**4 rows, a tenth of them without a DIN sample: the index and the velocity equal the NumPy
    reference within 1e-14 and the invalid samples are the same, with the default law parameters
    and with other ones and a ``w_min`` that is also negative.

    Mutants: ``tau_r`` used for the growth of the logistic law; ``tau``, ``k_n``, ``n_dep``,
    ``tau_r`` or ``s_floor`` replaced by its default value -> red."""
    rng = np.random.default_rng(8)
    n = 10_000
    s = rng.uniform(0.0, 1.0, n)
    s[:200] = 0.0
    s[200:400] = 1.0
    din = np.where(rng.uniform(size=n) < 0.5, rng.uniform(-0.1, 1.0, n), rng.uniform(0.0, 40.0, n))
    din[rng.uniform(size=n) < 0.1] = np.nan
    dt = np.exp(rng.uniform(math.log(60.0), math.log(5.0 * DAY), n))
    p = {**P, **law_p, "w_min": rng.uniform(*w_min_range, n) / DAY,
         "w_max": rng.uniform(0.5, 5.0, n) / DAY}
    got = step.call(law, s, din * 1e-3, dt, p=p, din_f=1e3)
    want_s, want_w, ok = ref.regulated_update(s, din * 1e-3, dt, p, law, 1e3)
    np.testing.assert_allclose(got[0], want_s, rtol=1e-14, atol=5e-16)      # s is of order 1
    np.testing.assert_allclose(got[1], want_w, rtol=1e-14, atol=0.0)
    assert np.array_equal(got[2], np.where(ok, 0.0, 1.0)) and 0 < got[2].sum() < n


def test_rule3_and_ast(monkeypatch):
    """The kernels are enrolled for the kernel rules and their rule-3 tables reach the edges: an
    index of 0, of ``s_floor`` and of 1, a DIN below, at and above ``n_dep`` (after the factor), a
    negative and a missing DIN, and both branches of every ``ops.select``.

    Mutant: the rows of a missing DIN removed from the table -> red."""
    from tests import test_physics_ast as ast_rules
    name = "kelp.modules.regulated_sinking"
    assert name in ast_rules.PHYSICS_MODULES
    assert regulated_sinking.KERNEL_FUNCTIONS == (rs_relax, rs_logistic, rs_w_term)
    real_select = ops.select
    seen = {}

    def select(cond, a, b):
        frame = sys._getframe(1)
        seen.setdefault((frame.f_code.co_name, frame.f_lineno), set()).add(bool(cond))
        return real_select(cond, a, b)

    monkeypatch.setattr(ops, "select", select)
    for fn in (rs_relax, rs_logistic):
        params = fn.__code__.co_varnames[:fn.__code__.co_argcount]
        rows = [dict(zip(params, row)) for row in ast_rules.RULE3_INPUTS[f"{name}.{fn.__name__}"]]
        assert {0.0, 1.0 / 101.0, 1.0} <= {r["rs_s"] for r in rows}
        assert any(r["din_ok"] == 0.0 for r in rows)
        valid = [r["din"] * r["din_f"] for r in rows if r["din_ok"] != 0.0]
        assert min(valid) < 0.0
        assert any(0.0 <= d < 0.5 for d in valid) and 0.5 in valid and any(d > 0.5 for d in valid)
        seen.clear()
        for r in rows:
            fn(*r.values())
        assert seen and all(branches == {True, False} for branches in seen.values()), (fn, seen)
