"""Super-individuals (``modules.bgc_traits``): the decay of ``bgc_n``, the drawn rate, the
retirement, the settings, the attributes and the ``kelp info`` lines.

The kernel tests call the generated drivers of the hooks (:class:`Rig`) with given samples; the
expected numbers are those of the published rules' reference model, or follow by hand from
``N exp(-m dt)``.  The replay of 1000 particles compares whole-number totals, so it first shows
that no weight is within 1e-6 of a rounding or a retirement threshold, where the last bit of
``exp`` could change a total.  The runs are configured runs on the 3 x 3 node patch of
``tests/test_primary_passive``.  Each test names the change of the source that turns it red.
"""
from __future__ import annotations

import contextlib
import io
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.api import BackwardPolicy, RunSubsteps
from kelp.api.ids import BUILTIN_MODULE_IDS
from kelp.api.preflight import StreamFieldInfo
from kelp.core.particles import ParticleState
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.engine.column import make_post_step, make_steps, make_update_step
from kelp.engine.preflight import preflight_modules
from kelp.engine.status import resolve_state
from kelp.modules import bgc_traits
from kelp.modules.bgc_traits import BgcTraits
from tests._info_refusal import info_error

DAY = 86400.0
HOUR = 3600.0
SEED = 20261214
DEAD = (int(S.RETIRED), int(R.MORTALITY))
NOTHING = (0, 0)
DRAWN = {"m0_median": 0.1 / DAY, "m0_sigma_ln": 0.5}
WARM = {"q10": 2.0, "t_ref": 10.0}
HEAD = "  modules.bgc_traits: "


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """One folder of generated drivers for the file: equal kernels are compiled once."""
    return tmp_path_factory.mktemp("drivers")


def _facts(**kw):
    fields = dict(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                  diffusion="off", composition=None, time_dir=1.0, uv_interp="barycentric",
                  clock_declared=True, var_uv_set=True, aux_streams=())
    fields.update(kw)
    return RunFacts(**fields)


def _preflight(settings, *, weights=None, units="degC", time_dir=1.0, streams=(), n=2, dt=HOUR,
               offset=0, rate_units=None):
    """The preflighted module of a run, as ``run_tracking`` resolves it: ``weights`` the seed
    file's column, ``units`` of the variable ``temp_var`` of the run's output, ``rate_units``
    those of the variable ``rate_var``, ``streams``
    ``(stream, role, units)`` of the auxiliary streams."""
    from tests.test_module_hooks import _context
    facts = _facts(time_dir=time_dir,
                   aux_streams=tuple((s, "fesom2", (role,)) for s, role, _u in streams))
    resolved = registry.resolve_modules({"bgc_traits": settings}, facts)
    context, _calls = _context(
        vertical="2d", dt=dt, time_dir=time_dir, n_particles=n, particle_offset=offset,
        diffusion_seed=SEED, _seed_weights=lambda: weights,
        _primary_units={settings.get("temp_var", "temp"): units,
                        **({settings["rate_var"]: rate_units} if "rate_var" in settings else {})},
        stream_fields={(s, role): StreamFieldInfo(s, role, ("x",), u, False)
                       for s, role, u in streams})
    return preflight_modules(resolved, context)


class Rig:
    """The module's drivers for ``n`` particles of a 2-D run, and their state."""

    def __init__(self, folder, settings, *, n, start=None, dt=HOUR, units="degC",
                 status=S.ALIVE, release_step=None):
        from kelp.tracking import _start_extras
        self.resolved = _preflight(settings, units=units, dt=dt, n=n)
        (self.module,) = self.resolved.modules
        mesh = SimpleNamespace(depth=np.full(n, 100.0), z_levels=np.array([0.0, 100.0]),
                               vertical_coord="zlevel", rotation=None)
        numerics = SimpleNamespace(dt=dt, integrator="rk2", w_interp="nearest", Dmin=1.0,
                                   z0b_min=1e-3, diffusion=SimpleNamespace(seed=SEED))
        self.init, _column = make_steps(self.resolved, mesh, numerics, folder,
                                        seed_columns={})
        self.update = make_update_step(self.resolved, mesh, numerics, folder)
        self.post = make_post_step(self.resolved, mesh, numerics, folder)
        self.dt, self.n = dt, n
        state = ParticleState(
            lon=np.zeros(n), lat=np.zeros(n), z=np.zeros(n),
            status=np.broadcast_to(np.asarray(status, dtype=np.int8), (n,)).copy(),
            failure_reason=np.zeros(n, dtype=np.int8), nearest_node=np.zeros(n, dtype=np.int32),
            release_step=np.zeros(n, dtype=np.int32) if release_step is None else release_step)
        column = None if start is None else np.broadcast_to(np.asarray(start, float), (n,))
        self.state = state.replace(extras=_start_extras(
            state, self.module.properties, None, beach_enabled=False, resumed=False,
            seed_weights=column))

    def __getitem__(self, name):
        return self.state.extras[name]

    def draw(self, mask=None, g=0):
        mask = np.ones(self.n, dtype=bool) if mask is None else mask
        self.state = self.init.run(self.state, mask, g=g, t=g * self.dt, dt=self.dt, time_dir=1.0,
                                   real_id=0, particle_offset=0)
        return self

    def decay(self, g=0, *, ok=None, **sample):
        """Stage 2 of the step ``g``; ``temp=`` or ``rate=`` the sample, ``ok`` its validity
        (default: finite)."""
        samples = None
        for role, value in sample.items():
            value = np.broadcast_to(np.asarray(value, dtype=np.float64), (self.n,)).copy()
            valid = np.isfinite(value) if ok is None else np.asarray(ok)
            samples = {("primary", 38, role): (value, valid.astype(np.float64))}
        self.state, _stored = self.update.run(self.state, t=g * self.dt, g=g, dt_abs=self.dt,
                                              time_dir=1.0, samples=samples, real_id=0,
                                              pid_offset=0)
        return self

    def retire(self, status0, g=0):
        """The proposals of the ``post_step`` kernel for the present (post-hook) state."""
        proposals, writes = self.post.step(
            self.state, np.asarray(status0, dtype=np.int8), None, vel=None, vel_next=None,
            dt_to_next=None, recon=None, step_len=self.dt, sigma_eta_start=None,
            sigma_eta_end=None, t_n=g * self.dt, g=g, time_dir=1.0, real_id=0, particle_offset=0)
        assert writes == {}
        return proposals


def _pairs(status, reason):
    return [(int(s), int(r)) for s, r in zip(status, reason)]


# ---------------------------------------------------------------------------
# the retirement
# ---------------------------------------------------------------------------

def test_retire_threshold(folder):
    """A weight equal to ``retire_below`` stays, the next number below it retires; a particle
    that was not ``ALIVE`` at the step start is never proposed.
    Mutants: ``<`` made ``<=`` -> red; the test of ``status0`` dropped, or made "not
    ``OUTSIDE``" -> red."""
    status0 = [S.ALIVE, S.ALIVE, S.NOT_RELEASED, S.BEACHED, S.SURFACED, S.SETTLED, S.RETIRED]
    rig = Rig(folder, {"m0": 0.0, "retire_below": 10.0}, n=len(status0), status=status0,
              start=[10.0, np.nextafter(10.0, 0.0)] + [0.0] * 5)
    (p,) = rig.retire(status0)
    assert _pairs(p.status, p.reason) == [NOTHING, DEAD] + [NOTHING] * 5


def test_retire_beats_same_step_stranding(folder):
    """A particle that strands in the step in which its weight falls below the threshold is
    proposed and ends ``RETIRED`` with ``MORTALITY``.
    Mutant: the kernel reads the status after the beaching hook -> red."""
    rig = Rig(folder, {"m0": 0.0, "retire_below": 10.0}, n=1, status=S.BEACHED, start=[9.0])
    proposals = rig.retire([S.ALIVE])
    assert _pairs(proposals[0].status, proposals[0].reason) == [DEAD]
    end = resolve_state(rig.state, np.array([S.ALIVE], dtype=np.int8), proposals)
    assert _pairs(end.status, end.failure_reason) == [DEAD]


# ---------------------------------------------------------------------------
# the rate and the decay
# ---------------------------------------------------------------------------

def test_rate_field_invalid(folder):
    """Rates of -1e-9, missing, 0 and 0.2 1/d: only the last decays; the first two are counted, a
    rate of exactly 0 is valid.  A value that is not a number is invalid whatever its flag says,
    and a sample flagged invalid (the sampler gives 0) whatever its value says.  The same rate
    in 1/s decays by the same amount.
    Mutants: a negative rate accepted -> red; the count raised on the valid samples -> red; the
    flag not read -> red; another factor for ``s-1`` -> red."""
    rig = Rig(folder, {"rate_var": "mort", "rate_units": "d-1"}, n=7, start=1e6)
    assert dict(rig.resolved.plan.constants["bgc_traits"]) == {"rate_factor": 1.0 / 86400.0}
    rig.decay(rate=[-1e-9, np.nan, 0.0, 0.2, np.nan, 0.0, 0.2], ok=[1, 0, 1, 1, 1, 0, 0])
    want = 1e6 * math.exp(-0.2 / 86400.0 * 3600.0)
    np.testing.assert_allclose(rig["bgc_n"], [1e6, 1e6, 1e6, want, 1e6, 1e6, 1e6], rtol=1e-15)
    assert rig["bgc_n"][:3].tolist() == [1e6, 1e6, 1e6]
    assert rig["bgc_n"][4:].tolist() == [1e6, 1e6, 1e6]
    assert rig["bgc_invalid_rate_steps"].dtype == np.int32
    assert rig["bgc_invalid_rate_steps"].tolist() == [1, 1, 0, 0, 1, 1, 1]
    rig = Rig(folder, {"rate_var": "mort", "rate_units": "s-1"}, n=1, start=1e6)
    assert dict(rig.resolved.plan.constants["bgc_traits"]) == {"rate_factor": 1.0}
    np.testing.assert_allclose(rig.decay(rate=0.2 / DAY)["bgc_n"], [want], rtol=1e-15)


def _rate(rig, before=1e6):
    """The rate of one step, from its decay."""
    return -np.log(rig["bgc_n"] / before) / rig.dt


def test_trait_q10(folder):
    """``m0 = 1e-6`` at 20 degC with ``q10 = 2``, ``t_ref = 10`` is 2e-6 1/s; without a
    temperature the rate is 0 and the step is counted.
    Mutant: ``m0`` itself without a temperature -> red."""
    rig = Rig(folder, {"m0": 1e-6, **WARM}, n=2, start=1e6, dt=1e6).decay(temp=[np.nan, 20.0])
    assert rig["bgc_n"][0] == 1e6
    np.testing.assert_allclose(_rate(rig)[1], 2e-6, rtol=1e-12)
    assert rig["bgc_invalid_rate_steps"].tolist() == [1, 0]


def test_kelvin_offset(folder):
    """293.15 of a variable in kelvin is 20 degC: 2e-6 1/s.
    Mutant: the offset not subtracted -> red."""
    rig = Rig(folder, {"m0": 1e-6, **WARM}, n=1, start=1e6, dt=1e6, units="K")
    np.testing.assert_allclose(_rate(rig.decay(temp=293.15)), 2e-6, rtol=1e-12)


def test_q10_below_reference_and_drawn(folder):
    """The scaling takes the drawn rate of each particle, and lowers it below ``t_ref``.
    Mutant: the temperature difference taken as an absolute value -> red."""
    rig = Rig(folder, {**DRAWN, **WARM}, n=3, start=1e6, dt=1e5).draw()
    rig.decay(temp=[0.0, 10.0, 25.0])
    np.testing.assert_allclose(_rate(rig) / rig["bgc_m0"], [0.5, 1.0, 2.0 ** 1.5], rtol=1e-12)


def test_q10_below_one_and_other_reference(folder):
    """``q10 = 0.5`` with ``t_ref = 15``: twice ``m0`` at 5 degC, ``m0`` at 15, half at 25; the
    limit of the exponent is positive.
    Mutants: the absolute value of ``log(q10)`` dropped -> red; ``t_ref`` fixed at 10 -> red;
    ``q10`` fixed at 2 -> red."""
    rig = Rig(folder, {"m0": 1e-6, "q10": 0.5, "t_ref": 15.0}, n=3, start=1e6, dt=1e5)
    assert rig.resolved.plan.constants["bgc_traits"]["x_max"] == 700.0 / math.log(2.0)
    rig.decay(temp=[5.0, 15.0, 25.0])
    np.testing.assert_allclose(_rate(rig), [2e-6, 1e-6, 0.5e-6], rtol=1e-12)


def test_underflow_to_zero(folder):
    """``m dt = 3600`` brings the weight to exactly ``+0.0``; the particle stays ``ALIVE``.
    Mutant: ``exp`` replaced by its first-order form -> red."""
    rig = Rig(folder, {"m0": 1.0}, n=1, start=1e6).decay()
    assert rig["bgc_n"][0] == 0.0 and not np.signbit(rig["bgc_n"][0])
    assert rig.state.status.tolist() == [int(S.ALIVE)]


def test_exact_decay(folder):
    """One million at 0.1 1/d for 240 steps of an hour is ``1e6 / e``.
    Mutant: ``1 - m dt`` for ``exp(-m dt)`` -> red."""
    rig = Rig(folder, {"m0": 0.1 / DAY}, n=1, start=1e6)
    for g in range(240):
        rig.decay(g)
    np.testing.assert_allclose(rig["bgc_n"], 1e6 * math.exp(-1.0), rtol=1e-12)
    assert round(float(rig["bgc_n"][0]), 4) == 367879.4412


def test_only_alive_decays(folder):
    """A particle that is not released yet, stranded, settled or at the surface keeps its weight.
    Mutant: ``BEACHED`` among the statuses of the decay -> red."""
    codes = [S.ALIVE, S.NOT_RELEASED, S.BEACHED, S.SETTLED, S.SURFACED, S.RETIRED, S.OUTSIDE]
    rig = Rig(folder, {"m0": 0.1 / DAY}, n=len(codes), status=codes, start=1e6).decay()
    assert (rig["bgc_n"] < 1e6).tolist() == [True] + [False] * 6


def test_guards(folder):
    """A temperature of a million degrees and a rate of 1e300 1/s: every number stays finite, the
    weight goes to 0; with ``m0 = 0`` it does not change, whatever the temperature.
    Mutant: the limit of the exponent dropped -> ``0 * inf`` and a weight that is NaN, red."""
    for m0, want in ((0.0, [1e6, 1e6]), (1e-6, [0.0, 1e6])):
        rig = Rig(folder, {"m0": m0, **WARM}, n=2, start=1e6).decay(temp=[1e6, -1e6])
        assert rig["bgc_n"].tolist() == want
        assert rig["bgc_invalid_rate_steps"].tolist() == [0, 0]
    rig = Rig(folder, {"rate_var": "mort", "rate_units": "s-1"}, n=1, start=1e6)
    assert rig.decay(rate=1e300)["bgc_n"].tolist() == [0.0]


# ---------------------------------------------------------------------------
# the draw
# ---------------------------------------------------------------------------

def test_draw(folder):
    """The rates of particles 0, 1, 2, released at step 0; the draw is keyed by the release step,
    not by the step of the pass that makes it, and by the module's id.  ``seed`` of the section
    takes the place of the run's.
    Mutants: keyed by the step ``g`` -> red; another module id in the key -> red; the section's
    ``seed`` not used -> red."""
    first = [0.171860038, 0.107150998, 0.056968147]
    rig = Rig(folder, DRAWN, n=3).draw()
    np.testing.assert_allclose(rig["bgc_m0"] * DAY, first, rtol=0, atol=1e-9)
    late = Rig(folder, DRAWN, n=3).draw(g=17)
    assert late["bgc_m0"].tolist() == rig["bgc_m0"].tolist()
    late = Rig(folder, DRAWN, n=3, release_step=np.array([0, 5, 9], dtype=np.int32)).draw(g=9)
    assert (late["bgc_m0"] == rig["bgc_m0"]).tolist() == [True, False, False]
    seeded = Rig(folder, {**DRAWN, "seed": 7}, n=3).draw()
    assert seeded["bgc_m0"].tolist() == [
        bgc_traits.bgc_draw_m0(7, 0, pid, 0, 38, 0.1 / DAY, 0.5) for pid in range(3)]
    assert all(a != b for a, b in zip(seeded["bgc_m0"], rig["bgc_m0"]))
    other = [bgc_traits.bgc_draw_m0(SEED, 0, pid, 0, 39, 0.1 / DAY, 0.5) * DAY for pid in range(3)]
    assert all(abs(a - b) > 1e-6 for a, b in zip(other, first))
    assert BUILTIN_MODULE_IDS["bgc_traits"] == 38 == BgcTraits.module_id == bgc_traits.MODULE_ID


# ---------------------------------------------------------------------------
# a thousand particles, whole-number totals
# ---------------------------------------------------------------------------

P, STEPS, TOTAL = 1000, 240, 599_600_000
#: the smallest accepted distance of a weight from a rounding or a retirement threshold
MARGIN = 1e-6
PID = np.arange(P, dtype=np.int64)
WEIGHTS = 1e5 * (2.0 + PID % 9)
RELEASE = ((PID % 60) - 10).astype(np.int32)


def _temperature(k):
    t = 10.0 + 5.0 * np.sin(2.0 * np.pi * k / 24.0 + PID)
    return np.where((7 * PID + k) % 97 == 0, np.nan, t)


def _quanta(n):
    """The weights in whole individuals, half to even."""
    return np.rint(n / 1.0).astype(np.int64)


def _reference(m0, n_min):
    """The replay with NumPy alone: the weights, the statuses and the invalid count at the end,
    with the smallest distance of a weight from a rounding threshold (in individuals) and of the
    weight of an ``ALIVE`` particle from ``n_min`` (relative) over all steps."""
    n, status = WEIGHTS.copy(), np.full(P, int(S.NOT_RELEASED))
    invalid, half, edge = 0, np.inf, np.inf
    for k in range(STEPS):
        status = np.where((status == S.NOT_RELEASED) & (k >= RELEASE), int(S.ALIVE), status)
        alive = status == S.ALIVE
        temp = _temperature(k)
        ok = np.isfinite(temp)
        m = np.where(ok, m0 * 2.0 ** ((np.where(ok, temp, 10.0) - 10.0) / 10.0), 0.0)
        invalid += int(np.count_nonzero(alive & ~ok))
        n = np.where(alive, n * np.exp(-m * HOUR), n)
        moved = n[alive]
        half = min(half, float(np.min(np.abs(np.abs(moved - np.rint(moved)) - 0.5))))
        if n_min is not None:
            edge = min(edge, float(np.min(np.abs(moved / n_min - 1.0))))
            status = np.where(alive & (n < n_min), int(S.RETIRED), status)
    return n, status, invalid, half, edge


def _replay(folder, settings):
    """240 steps through the generated drivers: release and draw, decay, retirement; per step the
    whole individuals of ``ALIVE``, ``NOT_RELEASED`` and ``RETIRED`` and the removed ones."""
    rig = Rig(folder, {**DRAWN, **WARM, **settings}, n=P, start=WEIGHTS, release_step=RELEASE,
              status=S.NOT_RELEASED)
    trace, removed = [], 0
    for k in range(STEPS):
        newly = (rig.state.status == S.NOT_RELEASED) & (k >= RELEASE)
        rig.state = rig.state.replace(status=np.where(newly, np.int8(S.ALIVE), rig.state.status))
        rig.draw(newly, g=k)
        status0, before = rig.state.status, _quanta(rig["bgc_n"])
        rig.decay(k, temp=_temperature(k))
        after = _quanta(rig["bgc_n"])
        removed += int((before - after).sum())
        if rig.post is not None:
            rig.state = resolve_state(rig.state, status0, rig.retire(status0, g=k))
        trace.append([int(after[rig.state.status == s].sum())
                      for s in (S.ALIVE, S.NOT_RELEASED, S.RETIRED)] + [removed])
    return rig, np.array(trace)


@pytest.mark.parametrize("n_min, alive, retired, removed, count", [
    (None, 235_696_629, 0, 363_903_371, 0),
    (1.5e5, 203_422_355, 51_730_344, 344_447_301, 346)])
def test_thousand_particles(folder, n_min, alive, retired, removed, count):
    """1000 particles of 2e5 to 1e6 individuals, released over 50 steps, with a drawn rate under a
    daily temperature cycle with gaps: at every step end the individuals of all slots and the
    removed ones sum to the start total, because every slot holds its weight from the start.
    Mutants: only the released slots filled at the start -> red; the weights rounded down in
    place of to the nearest -> red."""
    rig, trace = _replay(folder, {} if n_min is None else {"retire_below": n_min})
    m0 = rig["bgc_m0"]
    n, status, invalid, half, edge = _reference(m0, n_min)
    assert half >= MARGIN and edge >= MARGIN, (half, edge)
    assert _quanta(WEIGHTS).sum() == TOTAL
    assert (trace.sum(axis=1) == TOTAL).all()
    assert trace[0, 1] == 489_100_000
    assert trace[-1].tolist() == [alive, 0, retired, removed]
    np.testing.assert_allclose(rig["bgc_n"], n, rtol=1e-12)
    np.testing.assert_array_equal(rig.state.status, status)
    assert int(np.count_nonzero(rig.state.status == S.RETIRED)) == count
    assert int(rig["bgc_invalid_rate_steps"].sum()) == invalid
    if n_min is None:
        assert invalid == 2266
        assert abs(removed - float(np.sum(WEIGHTS - rig["bgc_n"]))) <= P / 2
        mean, se = float(np.mean(m0)) * DAY, float(np.std(m0, ddof=1)) * DAY / math.sqrt(P)
        assert abs(mean - 0.112176) < 5e-7
        assert abs(mean - 0.1 * math.exp(0.125)) < 4 * se


def test_total_needs_every_slot_filled():
    """The control of the test above: with the weights set only at the release, 1 before, the
    total jumps in each of the 49 later release steps."""
    totals = [int(_quanta(np.where(k >= RELEASE, WEIGHTS, 1.0)).sum()) for k in range(60)]
    assert int(np.count_nonzero(np.diff(totals))) == 49
    assert totals[-1] == TOTAL


# ---------------------------------------------------------------------------
# the settings
# ---------------------------------------------------------------------------

_TWO = ("give exactly one mortality source: m0, m0_median, or a rate field (rate_var, or "
        "rate_stream naming an auxiliary stream)")
_FIELD = {"rate_var": "mort", "rate_units": "d-1"}
_AUX = {"rate_stream": "bgc", "rate_units": "d-1"}
_FINITE = "valid: a finite number"


@pytest.mark.parametrize("raw, mode", [
    ({"m0": 0.0}, "constant"), ({"m0": 1}, "constant"),
    ({"m0_median": 1e-6, "m0_sigma_ln": 0.0}, "drawn"),
    (_FIELD, "field"), (_AUX, "field"), ({**_FIELD, "rate_stream": "primary"}, "field"),
    ({**_AUX, "q10": 1.0}, "field"), ({"m0": 1e-6, "t_ref": 10.0}, "constant"),
    ({"m0": 1e-6, **WARM, "temp_stream": "met"}, "constant"),
    ({"m0": 1e-6, "seed": None}, "constant")])
def test_parse_accepted(raw, mode):
    """The accepted sources; an auxiliary ``rate_stream`` alone is a source, ``q10 = 1`` with
    ``t_ref`` samples nothing."""
    module = BgcTraits.parse_config(raw)
    assert module.mode == mode
    fields = module.required_fields()
    assert len(fields) == (1 if mode == "field" or "temp_stream" in raw else 0)


@pytest.mark.parametrize("raw, message", [
    ({}, _TWO), ({"m0": 1e-6, **_FIELD}, _TWO), ({"m0": 1e-6, **_AUX}, _TWO),
    ({**DRAWN, **_AUX}, _TWO), ({"m0": 1e-6, **DRAWN}, _TWO),
    ({**_AUX, "rate_var": "mort"}, "rate_var: the stream 'bgc' names the variable in "
                                   "data.aux_streams.bgc.variables; remove rate_var"),
    ({"rate_stream": "bgc"}, "rate_units is required with a rate field; valid: s-1, d-1"),
    ({"rate_var": "mort", "rate_units": "per day"}, "rate_units: 'per day'; valid: s-1, d-1"),
    ({"m0": 1e-6, "rate_units": "d-1"},
     "rate_units: valid only with a rate field (m0 and m0_median are in s-1)"),
    ({**_AUX, **WARM}, "q10: 2.0: the rate field is the rate, nothing scales it; valid: leave "
                       "q10 out"),
    ({"rate_stream": "primary"}, "give rate_var for a rate from the run's own output"),
    ({"rate_stream": "primary", "rate_units": "d-1", "m0": 1e-6},
     "give rate_var for a rate from the run's own output"),
    ({"m0": 1e-6, **WARM, "temp_stream": "met", "temp_var": "T"},
     "temp_var: the stream 'met' names the variable in data.aux_streams.met.variables; remove "
     "temp_var"),
    ({"m0": 1e-6, "q10": 2.0}, "t_ref is required with q10 other than 1; valid: a finite number "
                               "of degrees Celsius"),
    ({"m0_median": 1e-6},
     "m0_sigma_ln is required: m0_median and m0_sigma_ln go together"),
    ({"m0": 1e-6, "m0_sigma_ln": 0.5},
     "m0_median is required: m0_median and m0_sigma_ln go together"),
    ({"m0": -1e-9}, "m0: -1e-09; valid: a finite number >= 0"),
    ({"m0_median": 0.0, "m0_sigma_ln": 0.5}, "m0_median: 0.0; valid: a finite number > 0"),
    ({"m0_median": 1e-6, "m0_sigma_ln": -0.5}, "m0_sigma_ln: -0.5; valid: a finite number >= 0"),
    ({"m0": 1e-6, "q10": 0.0, "t_ref": 10.0}, "q10: 0.0; valid: a finite number > 0"),
    ({"m0": 1e-6, "n0": 0.0}, "n0: 0.0; valid: a finite number > 0"),
    ({"m0": 1e-6, "retire_below": 0.0}, "retire_below: 0.0; valid: a finite number > 0"),
    ({"m0_median": math.inf, "m0_sigma_ln": 0.5}, f"m0_median: inf; {_FINITE}"),
    ({"m0_median": 1e-6, "m0_sigma_ln": math.nan}, f"m0_sigma_ln: nan; {_FINITE}"),
    ({"m0": 1e-6, "q10": 2.0, "t_ref": math.nan}, f"t_ref: nan; {_FINITE}"),
    ({"m0": 1e-6, "q10": 2.0, "t_ref": math.inf}, f"t_ref: inf; {_FINITE}"),
    ({"m0": 1e-6, "q10": math.inf, "t_ref": 1.0}, f"q10: inf; {_FINITE}"),
    ({"m0": math.nan}, f"m0: nan; {_FINITE}"),
    ({"m0": -1.0, "n0": math.inf}, f"n0: inf; {_FINITE}"),
    ({"m0": -1.0, "retire_below": math.inf}, f"retire_below: inf; {_FINITE}"),
    ({"m0": True}, f"m0: True; {_FINITE}"), ({"m0": "1e-6"}, f"m0: '1e-6'; {_FINITE}"),
    ({"m0": 1e-6, "seed": 7}, "seed: valid only with m0_median (nothing else is drawn)"),
    ({**_FIELD, "seed": 7}, "seed: valid only with m0_median (nothing else is drawn)"),
    ({**DRAWN, "seed": 2 ** 64}, f"seed: {2 ** 64}; valid: an integer in [0, 2**64)"),
    ({**DRAWN, "seed": 1.0}, "seed: 1.0; valid: an integer in [0, 2**64)"),
    ({"rate_var": 3, "rate_units": "d-1"},
     "rate_var: 3; valid: a variable name of the run's dataset"),
    ({"m0": 1e-6, "temp_stream": ""},
     "temp_stream: ''; valid: primary, or the name of a stream of data.aux_streams"),
    ({"m0": 1e-6, "k": 1, "a": 2}, "unknown keys a, k; valid: " + ", ".join(bgc_traits.KEYS))])
def test_parse_refused(raw, message):
    """Each refusal, word for word, through the registry; a number that is not finite is named
    before any range.
    Mutant: an auxiliary ``rate_stream`` not counted as a source -> red."""
    facts = _facts(aux_streams=(("bgc", "fesom2", ("rate",)), ("met", "fesom2", ("temp",))))
    with pytest.raises(ValueError) as exc:
        registry.resolve_modules({"bgc_traits": raw}, facts)
    assert str(exc.value) == f"modules.bgc_traits: {message}"


def test_canonical_config():
    """Every key with its value or default; ``seed`` only when set."""
    want = dict.fromkeys(bgc_traits.KEYS[:-1])
    want.update(m0=1.0, q10=1.0, n0=1.0, rate_stream="primary", temp_stream="primary",
                temp_var="temp")
    got = BgcTraits.parse_config({"m0": 1}).canonical_config()
    assert got == want and type(got["m0"]) is float
    got = BgcTraits.parse_config({**DRAWN, **WARM, "temp_stream": "met", "seed": 0,
                                  "retire_below": 5, "n0": 3}).canonical_config()
    assert got == {**want, "m0": None, **DRAWN, **WARM, "temp_stream": "met", "temp_var": None,
                   "seed": 0, "retire_below": 5.0, "n0": 3.0}


def _declared(raw):
    module = BgcTraits.parse_config(raw)
    return module, {p.name: p for p in module.properties()}


def test_declaration():
    """What each mode declares: the properties, the field, the kernels in hook order, the streams
    of draws, the proposals; the weights are frozen backward."""
    module, props = _declared({"m0": 1e-6, "n0": 5.0})
    assert list(props) == ["bgc_n"] and module.required_fields() == ()
    n = props["bgc_n"]
    assert (n.dtype, n.units, n.long_name, n.scope, n.initial, n.initial_from, n.to_write,
            n.restart) == ("float64", "1", "individuals represented by the particle", "record",
                           5.0, "seed_weight", True, True)
    assert module.rng_streams() == {} and module.proposals() == ()
    assert module.backward_policy() is BackwardPolicy.FREEZE_STATE
    assert module.resources().writes == frozenset()
    module, props = _declared({**DRAWN, **WARM, "temp_var": "T", "retire_below": 2.0})
    assert list(props) == ["bgc_n", "bgc_m0", "bgc_invalid_rate_steps"]
    m0, count = props["bgc_m0"], props["bgc_invalid_rate_steps"]
    assert (m0.dtype, m0.units, m0.scope, m0.initial, m0.to_write, m0.restart) == (
        "float64", "s-1", "record", 0.0, False, True)
    assert (count.dtype, count.units, count.scope, count.initial, count.to_write,
            count.restart) == ("int32", "1", "trajectory", 0, True, True)
    assert module.rng_streams() == {"init_draw": 0} and module.proposals() == (DEAD,)
    assert module.backward_proposals() == ()
    (field,) = module.required_fields()
    assert (field.stream, field.var, field.role, field.source_var, field.units) == (
        "primary", "temp", "passive_step", "T", None)
    assert [(k.hook, k.function.__name__, k.statuses) for k in module.kernels()] == [
        ("init_particles", "bgc_draw_m0", ("ALIVE",)), ("update_state", "bgc_decay_q10", ("ALIVE",)),
        ("post_step", "bgc_retire", ("ALIVE",))]
    module, props = _declared(_AUX)
    assert list(props) == ["bgc_n", "bgc_invalid_rate_steps"]
    (field,) = module.required_fields()
    assert (field.stream, field.var, field.role, field.source_var) == (
        "bgc", "rate", "passive_step", None)


# ---------------------------------------------------------------------------
# configured runs
# ---------------------------------------------------------------------------

@pytest.fixture
def runs(monkeypatch):
    """Each run writes its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.delenv("KELP_SHARED_FIELDS_GENERATION", raising=False)


COLUMN = [2e5, 5e5, 1e6, 3e5]


def _case(tmp, module, *, weights=COLUMN, units="degC", **sections):
    """The YAML of a 2-D run of four daily steps of the module, with a weight column or without."""
    from tests.test_primary_passive import SEEDS, _fesom2
    seeds = SEEDS if weights is None else [(*xy, 0.0, 0.0, w) for xy, w in zip(SEEDS, weights)]
    return _fesom2(tmp, modules={"bgc_traits": module}, seeds=seeds,
                   units=None if units is None else {"temp": units}, **sections)


def _run(cfg):
    """The trajectory arrays, the global attributes and the text of ``kelp run``."""
    from kelp.cli.main import main
    from kelp.writers import load_trajectories
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert not main(["run", str(cfg)])
    path = cfg.parent / "out.nc"
    with xr.open_dataset(path, decode_times=False) as ds:
        attrs = {k: v for k, v in ds.attrs.items() if k.startswith("bgc_traits_")}
        extra = {k: np.asarray(ds[k]) for k in ("bgc_n", "bgc_invalid_rate_steps") if k in ds}
    return {**load_trajectories(str(path)), **extra}, attrs, out.getvalue()


def _attributes(settings, **kw):
    resolved = _preflight(settings, **kw)
    (m,) = resolved.modules
    got = m.module.attributes(m.module.preflight(_context_of(settings, **kw)),
                              RunSubsteps(1, HOUR))
    assert all(type(v) in (str, float) for v in got.values()), got
    assert {k: v for k, v in resolved.plan.attributes.items() if k in got} == got
    return {k[len("bgc_traits_"):]: v for k, v in got.items()}


def _context_of(settings, **kw):
    """The context the module's own ``preflight`` gets."""
    seen = []
    real = BgcTraits.preflight

    def spy(self, context):
        seen.append(context)
        return real(self, context)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(BgcTraits, "preflight", spy)
        _preflight(settings, **kw)
    return seen[0]


def test_attributes():
    """The global attributes of each mode, from the module's own preflight: a field from the run's
    output names its variable, one from a stream the stream, never both; where the start weights
    come from; no value is None or a truth value.
    Mutants: ``rate_var`` written beside the stream -> red; ``n_init`` always ``n0`` -> red; the
    limit of the retirement left out -> red."""
    weights = np.array([2.0, 3.0])
    assert _attributes({"m0": 1e-6}) == {
        "mode": "constant", "m0": 1e-6, "q10": 1.0, "n0": 1.0, "n_init": "n0"}
    assert _attributes({**DRAWN, **WARM, "temp_var": "T", "retire_below": 5.0}, weights=weights,
                       units="K") == {
        "mode": "drawn", "m0_median": 0.1 / DAY, "m0_sigma_ln": 0.5, "q10": 2.0, "t_ref": 10.0,
        "temp_offset": 273.15, "temp_var": "T", "n0": 1.0, "n_init": "seed_weight",
        "retire_below": 5.0}
    assert _attributes(_FIELD) == {
        "mode": "field", "rate_units": "d-1", "rate_var": "mort", "q10": 1.0, "n0": 1.0,
        "n_init": "n0"}
    assert _attributes(_AUX, streams=(("bgc", "rate", "d-1"),)) == {
        "mode": "field", "rate_units": "d-1", "rate_stream": "bgc", "q10": 1.0, "n0": 1.0,
        "n_init": "n0"}
    assert _attributes({"m0": 0.0, **WARM, "temp_stream": "met"},
                       streams=(("met", "temp", "C"),)) == {
        "mode": "constant", "m0": 0.0, "q10": 2.0, "t_ref": 10.0, "temp_offset": 0.0,
        "temp_stream": "met", "n0": 1.0, "n_init": "n0"}


def test_run_with_temperature(tmp_path, runs):
    """``kelp run`` with a temperature of 293.15 K and a weight column: four days at ``2 m0``; the
    attributes, the property's records and the count reach the file, the run log names the
    invalid samples.  The same without the column starts at ``n0``.
    Mutant: ``n_init`` always ``n0`` -> red."""
    module = {"m0": 0.1 / DAY, **WARM, "n0": 40.0}
    fields = {"fields": {"temp": 293.15}, "units": "K"}
    traj, attrs, text = _run(_case(tmp_path / "a", module, **fields))
    np.testing.assert_allclose(traj["bgc_n"][:, -1], np.array(COLUMN) * math.exp(-0.8), rtol=1e-6)
    assert traj["bgc_invalid_rate_steps"].tolist() == [0, 0, 0, 0]
    assert attrs["bgc_traits_n_init"] == "seed_weight" and attrs["bgc_traits_temp_offset"] == 273.15
    assert attrs["bgc_traits_temp_var"] == "temp" and "bgc_traits_temp_stream" not in attrs
    assert "bgc_traits: 0 particle-steps with an invalid temperature sample so far, mortality 0 " \
           "for them\n" in text
    traj, attrs, _text = _run(_case(tmp_path / "b", module, weights=None, **fields))
    np.testing.assert_allclose(traj["bgc_n"][:, -1], 40.0 * math.exp(-0.8), rtol=1e-6)
    assert attrs["bgc_traits_n_init"] == "n0"


def test_leg_summary():
    """The running total in the word of the sampled field; no line without a sampled field."""
    arrays = {"bgc_invalid_rate_steps": np.array([2 ** 31 - 1, 2, 0], dtype=np.int32)}
    text = f"bgc_traits: {2 ** 31 + 1} particle-steps with an invalid {{}} sample so far, " \
           "mortality 0 for them"
    assert BgcTraits.parse_config({"m0": 0.0, **WARM}).leg_summary(arrays) == \
        text.format("temperature")
    assert BgcTraits.parse_config(_FIELD).leg_summary(arrays) == text.format("rate")
    assert BgcTraits.parse_config(DRAWN).leg_summary({}) is None


_UNITS_VALID = ("valid: K, degC, C, kelvin, Kelvin, deg_C, degree_C, degrees_C, degree_Celsius, "
                "degrees_Celsius, celsius, Celsius, grad C, °C")


def test_celsius_spellings_are_those_of_the_statistics():
    """One list of temperature units in KELP (the module cannot import the other copy)."""
    from kelp.statistics.collection import THETA_CELSIUS, THETA_KELVIN
    assert set(bgc_traits.CELSIUS_UNITS) == set(THETA_CELSIUS) | {"C"}
    assert set(bgc_traits.KELVIN_UNITS) == set(THETA_KELVIN)


@pytest.mark.parametrize("units, offset", [("K", 273.15), ("C", 0.0), ("degC", 0.0)])
def test_preflight_units(units, offset):
    """The offset of an accepted spelling; ``x_max`` keeps ``q10 ** x`` below ``e ** 700``."""
    constants = _preflight({"m0": 1e-6, **WARM}, units=units).plan.constants["bgc_traits"]
    assert constants == {"m0": 1e-6, "q10": 2.0, "t_ref": 10.0, "temp_offset": offset,
                         "x_max": 700.0 / math.log(2.0)}


def test_preflight_refusals(tmp_path, runs):
    """Refused before any output, in ``kelp run`` and ``kelp info`` with one text: a temperature
    in another unit or without one, a seed weight of 0 (named with the particle's id), a backward
    run with ``retire_below``.
    Mutants: ``> 0`` of the seed weights made ``>= 0`` -> red; a missing unit taken as Celsius ->
    red."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    module = {"m0": 1e-6, **WARM}
    cases = [
        (module, {"units": "degF"}, "modules.bgc_traits: the units 'degF' of temp are not a "
                                    f"kelvin or Celsius spelling; {_UNITS_VALID}"),
        (module, {"units": None}, "modules.bgc_traits: temp has no units attribute (kelvin or "
                                  f"Celsius?); {_UNITS_VALID}"),
        ({"m0": 1e-6}, {"weights": [1.0, 2.0, 0.0, 0.0]},
         "modules.bgc_traits: seed weight 0.0 of particle 2 is not > 0; valid: a number of "
         "individuals > 0 in the fifth column"),
        ({"m0": 1e-6, "retire_below": 1.0},
         {"mode": {"time_dir": -1.0}, "time": {"start_time_idx": 5}},
         "modules.bgc_traits: the status proposals retired/mortality cannot run backward (a "
         "proposed status change is not time-reversible); valid: a forward run")]
    for i, (raw, kw, message) in enumerate(cases):
        cfg = _case(tmp_path / str(i), raw, **kw)
        with pytest.raises(ValueError) as exc:
            run_tracking(load_config(str(cfg)))
        assert str(exc.value) == message
        assert info_error(cfg).removeprefix("modules: ") == message
        assert not (cfg.parent / "out.nc").exists()
    with pytest.raises(ValueError, match="seed weight -1.0 of particle 11 is not > 0"):
        _preflight({"m0": 1e-6}, weights=np.array([3.0, -1.0]), offset=10)


PER_DAY = ("d-1", "1/d", "day-1", "1/day", "d^-1", " d-1 ")
PER_SECOND = ("s-1", "1/s", "s^-1", " 1/s ")


def _rate_case(source, configured, found):
    """``_preflight`` of a rate field with the units ``found``; its warnings."""
    if source == "primary":
        settings, kw = {"rate_var": "mort", "rate_units": configured}, {"rate_units": found}
    else:
        settings = {"rate_stream": "bgc", "rate_units": configured}
        kw = {"streams": (("bgc", "rate", found),)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        resolved = _preflight(settings, **kw)
    assert resolved.plan.constants["bgc_traits"] == {
        "rate_factor": bgc_traits.RATE_FACTORS[configured]}
    return [str(w.message) for w in caught if "units" in str(w.message)]


@pytest.mark.parametrize("source, where", [
    ("primary", "the rate variable 'mort' of the run's output"),
    ("stream", "the role 'rate' of stream 'bgc'")])
def test_rate_units_contradiction_warns(source, where):
    """A field that declares the other time unit than ``rate_units``: one warning, and the
    configured factor stays.
    Mutants: no warning -> red; one direction only -> red; the factor taken from the attribute
    -> red."""
    for configured, spellings in (("s-1", PER_DAY), ("d-1", PER_SECOND)):
        for found in spellings:
            assert _rate_case(source, configured, found) == [
                f"modules.bgc_traits: {where} has the units '{found.strip()}', but rate_units "
                f"is {configured}; the configured {configured} is used"], found


@pytest.mark.parametrize("source", ["primary", "stream"])
def test_rate_units_no_warning(source):
    """Units that agree, are missing or are not recognised: no warning."""
    for configured, agree in (("d-1", PER_DAY), ("s-1", PER_SECOND)):
        for found in agree + (None, "", "day", "per day", "m s-1", "D-1"):
            assert _rate_case(source, configured, found) == [], (configured, found)


def _notes(settings, **kw):
    lines = [x for x in _preflight(settings, **kw).plan.lines if x.startswith("  modules.")]
    assert all(x.startswith(HEAD) for x in lines), lines
    return [x[len(HEAD):] for x in lines]


def test_info_notes(tmp_path, runs):
    """The lines of ``kelp info``, exactly, and the text of every choice; a label of 19 characters
    or more is followed by one space.
    Mutant: the label only padded to 19 characters -> no space after the colon, red."""
    from tests.test_primary_passive import _info
    text = _info(_case(tmp_path, {**DRAWN, **WARM, "retire_below": 1000, "seed": 7}))
    assert [x for x in text.splitlines() if "modules.bgc_traits:" in x] == [
        "  modules.bgc_traits: super-individual weight bgc_n, mortality drawn once per particle "
        "(log-normal, median 1.157e-06 s-1, sigma_ln 0.5), times Q10 2 ** ((T - 10 degC) / 10) "
        "with T = temp from the run's output (units degC)",
        "  modules.bgc_traits: setup: bgc_n from the seed file's weight column on every particle "
        "(4 values from 200000 to 1000000)",
        "  modules.bgc_traits: retirement: below 1000 individuals (retired, mortality)",
        "  modules.bgc_traits: per particle: 20 bytes (checkpoint 20)",
        "  modules.bgc_traits: draws: seed 7"]
    weight = "super-individual weight bgc_n, mortality "
    assert _notes({"m0": 0.1 / DAY}) == [
        weight + "m0 = 1.157e-06 s-1 on every particle",
        "setup: bgc_n = n0 = 1 on every particle (the seed file has no weight column)",
        "retirement: none", "per particle: 8 bytes (checkpoint 8)"]
    assert _notes({**DRAWN, "n0": 2.5}, n=0, time_dir=-1.0) == [
        weight + "drawn once per particle (log-normal, median 1.157e-06 s-1, sigma_ln 0.5)",
        "setup: bgc_n = n0 = 2.5 on every particle (no seed file to read)", "retirement: none",
        "per particle: 16 bytes (checkpoint 16)",
        "backward: frozen, the weights keep their setup values"]
    notes = _notes(_AUX, streams=(("bgc", "rate", "d-1"),))
    assert notes[0] == weight + "from the field rate (stream 'bgc', units d-1)"
    assert notes[3] == "per particle: 12 bytes (checkpoint 12)"
    assert _notes({"rate_var": "mort", "rate_units": "s-1"})[0] == (
        weight + "from the field rate (variable 'mort' of the run's output, units s-1)")
    assert _notes({"m0": 0.1 / DAY, **WARM, "temp_stream": "met"},
                  streams=(("met", "temp", "K"),))[0] == (
        weight + "m0 = 1.157e-06 s-1 on every particle, times Q10 2 ** ((T - 10 degC) / 10) with "
        "T = role temp of stream 'met' (units K)")


def test_other_labels_unchanged():
    """The label of a shorter module name keeps its bytes: padded to 19 characters."""
    from tests import test_sea_ice_two_state_module as ts
    line = ts._notes(ts._preflight({}, vertical="z_level"))[4]
    assert line == "  modules.sea_ice:   initial state: water; backward: refused (forward run)"


def test_backward_counter_zero(tmp_path, runs, monkeypatch):
    """A backward run never calls the decay: the weights stay at the seed file's, the count at 0
    although every temperature is missing; the forward run of the same files counts them.
    Mutant: the backward policy ALLOW -> red."""
    from kelp.engine.column import UpdateStep
    calls, real = [], UpdateStep.run

    def spy(self, *args, **kwargs):
        calls.append(kwargs["g"])
        return real(self, *args, **kwargs)
    monkeypatch.setattr(UpdateStep, "run", spy)
    module = {"m0": 0.1 / DAY, **WARM}
    fields = {"fields": {"temp": np.nan}}
    traj, _attrs, _text = _run(_case(tmp_path / "f", module, **fields))
    assert calls == [0, 1, 2, 3]
    assert traj["bgc_invalid_rate_steps"].tolist() == [4, 4, 4, 4]
    calls.clear()
    traj, _attrs, _text = _run(_case(tmp_path / "b", module, mode={"time_dir": -1.0},
                                     time={"start_time_idx": 5}, **fields))
    assert calls == []
    assert traj["bgc_invalid_rate_steps"].tolist() == [0, 0, 0, 0]
    np.testing.assert_array_equal(traj["bgc_n"], np.repeat(np.array(COLUMN)[:, None], 4, axis=1))


def test_kernels_enrolled():
    """The rules for kernels are checked on this module (``tests/test_physics_ast``)."""
    from tests import test_physics_ast as rules
    assert "kelp.modules.bgc_traits" in rules.PHYSICS_MODULES
    names = {f"kelp.modules.bgc_traits.{fn.__name__}" for fn in bgc_traits.KERNEL_FUNCTIONS}
    assert names <= set(rules.RULE3_INPUTS)


def test_weight_bound(tmp_path, runs):
    """The start values against ``statistics.weights.max`` of a weight read from ``bgc_n``, in
    ``kelp run`` and ``kelp info``: ``n0`` at the bound runs; ``n0`` above it, and a seed weight
    above it beside an ``n0`` below it, are refused before any output; a seed column below the
    bound runs beside an ``n0`` above it.
    Mutant: the bound compared with ``n0`` in place of the seed file's column -> red."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from tests.test_primary_passive import _info
    weights = {"property": "bgc_n", "quantum": 1.0, "max": 1e6, "units": "individuals"}

    def case(name, n0, column):
        return _case(tmp_path / name, {"m0": 1e-6, "n0": n0}, weights=column, statistics={
            "weights": weights, "windows": {"w": {"every_days": 10}},
            "items": [{"name": "b", "type": "budget", "window": "w", "by": ["window"],
                       "weighted": True}]})
    for name, n0, column in (("at", 1e6, None), ("column", 2e6, [1.0, 2.0, 3.0, 1e6])):
        cfg = case(name, n0, column)
        _info(cfg)
        _run(cfg)
    for name, n0, column, value, pid in (("n0", 2e6, None, "2000000.0", 0),
                                         ("seed", 1.0, [1.0, 2.0, 1000001.0, 3.0], "1000001.0", 2)):
        cfg = case(name, n0, column)
        with pytest.raises(ValueError) as exc:
            run_tracking(load_config(str(cfg)))
        text = str(exc.value)
        assert "statistics.weights" in text and "bgc_n" in text and value in text, text
        assert f"particle {pid} " in text, text
        assert info_error(cfg).endswith(text)
        assert not (cfg.parent / "out.nc").exists()
