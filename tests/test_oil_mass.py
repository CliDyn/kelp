"""The mass of the oil in whole quanta: at the release, in every step, in the statistics, and at the
bounds the configuration accepts.

``oil_q0`` holds the released mass in quanta; the slick's evaporated quanta ``E`` follow from its
evaporated fraction, ``oil_mass = (oil_q0 - E) q`` and ``oil_mass_evap = E q``.  A statistics weight
is ``rint(oil_mass / q)``, so the weights and ``E`` add up to the released quanta exactly.

The case of 30 000 particles over 500 steps runs the module's own drivers; its fates (rise,
entrainment, stranding, exit, expiry) are drawn in this file, not physics.  Its expected totals
were worked out apart from the kernels, with NumPy.

Each test names the mutants of the source that turn it red.
"""
from __future__ import annotations

import math
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from kelp.numerics.interpolate import HAS_NUMBA
from kelp.statistics.weights_kernel import quantise_dynamic
from tests import _oil_reference as ref
from tests import _surface_drift_synth as sd
from tests._info_refusal import info_error
from tests.test_oil_config import (BARE, FLAT, _info, _run_config, check, refused, section,
                                   shaped)
from tests.test_oil_kernels import ALIVE, PCT_D, SURFACED, step

ALIVE_, BEACHED, OUTSIDE, NOT_RELEASED, EXPIRED, SLICK = 1, 2, 3, 4, 5, 6
Q24 = 2.0 ** -24


@pytest.fixture(autouse=True)
def _folder(tmp_path_factory, monkeypatch):
    """A folder of the file's own for the generated drivers."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "oil_mass"))


def _jit() -> bool:
    if not HAS_NUMBA:
        return False
    from numba import config
    return not config.DISABLE_JIT


compiled_only = pytest.mark.skipif(not _jit(), reason="30 000 particles over 500 steps need the "
                                                      "compiled drivers")


# ---------------------------------------------------------------------------
# the release and the update of one particle
# ---------------------------------------------------------------------------

class Rig:
    """The module's ``init_particles`` and ``update_state`` drivers in a 2-D run without a
    stream, and the state of its particles, all ``NOT_RELEASED`` with their seed mass."""

    def __init__(self, folder, masses, **settings):
        from kelp.core.particles import ParticleState
        from kelp.engine import registry
        from kelp.engine.capabilities import RunFacts
        from kelp.engine.column import make_steps, make_update_step
        from kelp.engine.preflight import preflight_modules
        from kelp.tracking import _start_extras
        from tests.test_module_hooks import _context
        masses = np.array(masses, dtype=np.float64)
        self.n = n = masses.size
        resolved = registry.resolve_modules(
            {"oil": section(**BARE, **settings)},
            RunFacts(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2",
                     diffusion="off", composition=None, time_dir=1.0, aux_streams=()))
        context, _calls = _context(
            vertical="2d", z_levels=None, n_particles=n, release_step=np.zeros(n, np.int64),
            release_z=np.zeros(n), _seed_weights=lambda: masses,
            _primary_units={"temp": "degC", "salt": "psu"})
        resolved = preflight_modules(resolved, context)
        mesh = SimpleNamespace(depth=np.full(n, 100.0), z_levels=np.array([0.0, 100.0]),
                               vertical_coord="zlevel", rotation=None)
        numerics = SimpleNamespace(dt=600.0, integrator="rk2", w_interp="nearest", Dmin=1.0,
                                   z0b_min=1e-3, diffusion=SimpleNamespace(seed=1))
        self.init, _column = make_steps(resolved, mesh, numerics, folder, file_times=None,
                                        seed_columns={})
        self.update = make_update_step(resolved, mesh, numerics, folder)
        state = ParticleState(
            lon=np.zeros(n), lat=np.zeros(n), z=np.zeros(n),
            status=np.full(n, NOT_RELEASED, dtype=np.int8), failure_reason=np.zeros(n, np.int8),
            nearest_node=np.zeros(n, np.int32), release_step=np.zeros(n, np.int32))
        self.state = state.replace(extras=_start_extras(
            state, resolved.modules[0].properties, None, beach_enabled=False, resumed=False,
            seed_weights=masses))

    def __getitem__(self, name):
        return self.state.extras[name]

    @property
    def status(self):
        return np.array(self.state.status)

    def release(self, mask, g=0):
        status = np.where(mask, np.int8(ALIVE_), self.state.status).astype(np.int8)
        self.state = self.init.run(self.state.replace(status=status), np.asarray(mask), g=g,
                                   t=600.0 * g, dt=600.0, time_dir=1.0, real_id=0,
                                   particle_offset=0)

    def weather(self, temp, g=0):
        ok = np.ones(self.n)
        samples = {("primary", 37, "temp"): (np.array(temp, dtype=np.float64), ok),
                   ("primary", 37, "salt"): (np.full(self.n, 35.0), ok)}
        self.state, _stored = self.update.run(self.state, t=600.0 * g, g=g, dt_abs=600.0,
                                              time_dir=1.0, samples=samples, real_id=0,
                                              pid_offset=0)

    def set_status(self, status):
        self.state = self.state.replace(status=np.asarray(status, dtype=np.int8))


def test_release_quanta(tmp_path):
    """The released mass in quanta, ties to even: 2.5 and 3.5 quanta give 2 and 4, and
    ``oil_mass`` is that many quanta bit for bit; a particle not released yet keeps the mass of
    the seed file, its ``oil_q0`` and its status.

    Mutant: ``floor(m/q + 1/2)`` -> red (3 quanta)."""
    rig = Rig(tmp_path, [2.5, 3.5, 7.25, 0.75], mass_quantum_kg=1.0, mass_max_kg=8.0)
    rig.release([True, True, False, True])
    assert rig["oil_q0"].dtype == np.int64
    assert rig["oil_q0"].tolist() == [2, 4, 0, 1] and rig["oil_mass"].tolist() == [2.0, 4.0, 7.25,
                                                                                  1.0]
    assert rig.status.tolist() == [SLICK, SLICK, NOT_RELEASED, SLICK]
    rig.weather(np.full(4, 10.0))
    assert rig["oil_mass"][2] == 7.25 and rig["oil_f_evap"][2] == 0.0


def test_eq1_bit_for_bit():
    """``oil_mass = (Q0 - E) q`` and ``oil_mass_evap = E q`` with ``E = floor(Q0 F + 1/2)`` in the
    slick; a droplet keeps both.

    Mutants: ``E = rint(Q0 F)`` -> red (10 quanta at 0.25 give 2, not 3); the masses formed for a
    droplet -> red."""
    def masses(q0, f, q, status=SURFACED):
        got = step("oil_stage2_v1_surface", evap_scheme=0.0, oil_q0=q0, oil_f_evap=f, q=q,
                   status=status, oil_mass=0.7, oil_mass_evap=0.2)
        return got["oil_mass"], got["oil_mass_evap"]
    assert masses(10.0, 0.25, 0.5) == (3.5, 1.5)
    assert masses(10.0, 0.25, 0.5, status=ALIVE) == (0.7, 0.2)
    rng = np.random.default_rng(8)
    for q in (2.0 * Q24, 0.3, 1e-3):
        q0 = np.rint(rng.uniform(1.0, 2.0 ** 24, 2000))
        f = rng.uniform(0.0, 1.0, 2000)
        got = np.array([masses(a, b, q) for a, b in zip(q0.tolist(), f.tolist())])
        e = ref.evaporated_quanta(q0, f)
        np.testing.assert_array_equal(got[:, 0], (q0 - e) * q)
        np.testing.assert_array_equal(got[:, 1], e * q)
        np.testing.assert_array_equal(np.rint(got[:, 0] / q), q0 - e)


def test_slow_late_stage():
    """A heavy oil at 15 degC, 1000 quanta, 500 steps of 600 s: the evaporated quanta follow
    the fraction to 70.

    Mutant: the quanta summed from rounded increments -> red (43)."""
    state = {"oil_f_evap": 0.0, "oil_mass": 1000.0, "oil_mass_evap": 0.0}
    for _ in range(500):
        got = step("oil_stage2_v1_surface", temp=15.0, pct_d=PCT_D["heavy"], oil_q0=1000.0,
                   q=1.0, **state)
        state = {k: got[k] for k in state}
    assert (state["oil_mass_evap"], state["oil_mass"]) == (70.0, 930.0)


# ---------------------------------------------------------------------------
# 30 000 particles over 500 steps
# ---------------------------------------------------------------------------

N, STEPS, SEED, TOY = 30_000, 500, 2024, 99
STATUSES = {"not_released": NOT_RELEASED, "alive": ALIVE_, "beached": BEACHED, "outside": OUTSIDE,
            "expired": EXPIRED, "surfaced": SLICK}


def _draws():
    """``(uniform(pid, step, stream), fates(...))``, compiled."""
    from numba import njit
    from kelp.api import ops
    from kelp.backends.numba.ops_numba import register_physics_modules
    register_physics_modules(("kelp.modules.oil",))

    @njit
    def uniform(pid, g, stream):
        out = np.empty(pid.size)
        code = ops.comp_code(0, stream, TOY)
        for i in range(pid.size):
            out[i] = ops.rng_uniform01(SEED, 0, pid[i], g, code)
        return out

    @njit
    def fates(status, pid, rel, g):
        """The statuses after step ``g``: entrained with p 0.2 (not in the step of the release),
        surfaced 0.3, stranded 0.002, expired 400 steps after the release, left 0.001; the last
        one that holds wins."""
        new = status.copy()
        entrain = ops.comp_code(0, 1, 37)
        for i in range(pid.size):
            s = status[i]
            if s == NOT_RELEASED:
                continue
            if s == SLICK and rel[i] < g and ops.rng_uniform_pair(SEED, 0, pid[i], g,
                                                                  entrain)[0] < 0.2:
                new[i] = ALIVE_
            up = ops.rng_uniform01(SEED, 0, pid[i], g, ops.comp_code(0, 1, TOY))
            if s == ALIVE_ and up < 0.3:
                new[i] = SLICK
            mobile = s == ALIVE_ or s == SLICK
            if mobile and ops.rng_uniform01(SEED, 0, pid[i], g, ops.comp_code(0, 2, TOY)) < 0.002:
                new[i] = BEACHED
            if g + 1 - rel[i] >= 400 and s != OUTSIDE and s != EXPIRED:
                new[i] = EXPIRED
            if mobile and ops.rng_uniform01(SEED, 0, pid[i], g, ops.comp_code(0, 3, TOY)) < 0.001:
                new[i] = OUTSIDE
        return new
    return uniform, fates


def _budget_run(folder, pid):
    """The drivers over the particles ``pid``: the final state, and per step the quanta by status,
    the evaporated quanta, and whether both masses are exact."""
    uniform, fates = _draws()
    m0 = 0.5 + 1.5 * uniform(pid, 0, 9)
    rel = np.where(pid % 3 == 0, 0, 1 + np.floor(199.0 * uniform(pid, 0, 8)).astype(np.int64))
    rig = Rig(folder, m0, mass_max_kg=2.0, pct_d=PCT_D["medium"], f_max=0.5)
    q = 2.0 * Q24
    q0 = np.rint(m0 / q).astype(np.int64)
    temp = 10.0 + 5.0 * np.sin(pid.astype(float))
    weight, flags = np.empty(pid.size, np.int64), np.empty(pid.size, np.uint8)

    def by_status():
        assert quantise_dynamic(rig["oil_mass"], q, 2.0, weight, flags) == 0
        return [int(weight[rig.status == code].sum()) for code in STATUSES.values()]
    total = sum(by_status())
    assert total == int(q0.sum())
    bins, evaporated, exact = [], [], True
    for g in range(STEPS):
        now = (rig.status == NOT_RELEASED) & (rel <= g)
        if now.any():
            rig.release(now, g)
        rig.weather(temp, g)
        rig.set_status(fates(rig.status, pid, rel, g))
        bins.append(by_status())
        e = ref.evaporated_quanta(rig["oil_q0"].astype(float), rig["oil_f_evap"])
        evaporated.append(int(e.sum()))
        out = rig.status == NOT_RELEASED
        exact &= (np.array_equal(rig["oil_mass_evap"], e * q)
                  and np.array_equal(rig["oil_mass"], np.where(out, m0, (q0 - e) * q))
                  and np.array_equal(rig["oil_q0"], np.where(out, 0, q0)))
    return SimpleNamespace(rig=rig, m0=m0, q=q, total=total, exact=exact,
                           bins=np.array(bins, np.int64), evaporated=np.array(evaporated, np.int64))


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    return _budget_run(tmp_path_factory.mktemp("whole"), np.arange(N, dtype=np.int64))


@compiled_only
def test_budget_closure_driver(whole):
    """At every step end the released quanta minus the statistics weights over all statuses are
    the evaporated quanta, exactly; both masses of every particle are whole quanta that follow from
    its fraction, and those of a particle not released yet are the seed's; the final shares; the
    evaporated mass against ``sum(m0 F)`` within one quantum per particle.

    Mutants: the masses from the fraction of the step start, or the quanta summed from rounded
    increments -> red."""
    assert whole.q == 1.1920928955078125e-07 and 2.0 / whole.q == 16777216
    assert whole.total == 315448975360 and whole.exact
    np.testing.assert_array_equal(whole.total - whole.bins.sum(axis=1), whole.evaporated)
    share = dict(zip(STATUSES, (whole.bins[-1] / whole.total).round(6).tolist()))
    assert share == {"not_released": 0.0, "alive": 0.040197, "beached": 0.121045,
                     "outside": 0.193609, "expired": 0.434572, "surfaced": 0.055688}
    assert round(whole.evaporated[-1] / whole.total, 6) == 0.15489
    assert (whole.bins.max(axis=0) > 0).all()
    kg = float(whole.evaporated[-1]) * whole.q
    fractions = float(np.sum(whole.m0 * whole.rig["oil_f_evap"]))
    assert (round(kg, 9), round(fractions, 9)) == (5824.538110852, 5824.538113518)
    assert abs(kg - fractions) <= 0.0036


@compiled_only
def test_shards_same_quanta(whole, tmp_path):
    """Four shards of the same particles in another order: every particle bit for bit, the sum of
    their quanta by status at every step, and the sum of their totals are those of the whole run.

    Mutant: the quantum formed from the largest mass of the run's own seeds -> red."""
    rng = np.random.default_rng(5)
    bins, total = np.zeros_like(whole.bins), 0
    for shard in range(4):
        pid = np.arange(shard, N, 4, dtype=np.int64)
        rng.shuffle(pid)
        part = _budget_run(tmp_path, pid)
        assert part.exact and part.m0.max() < 2.0
        bins += part.bins
        total += part.total
        for name in ("oil_mass", "oil_q0", "oil_mass_evap", "oil_f_evap"):
            np.testing.assert_array_equal(part.rig[name], whole.rig[name][pid], err_msg=name)
        np.testing.assert_array_equal(part.rig.status, whole.rig.status[pid])
    np.testing.assert_array_equal(bins, whole.bins)
    assert total == whole.total


def test_headroom():
    """The room of the integer sums with the default quantum: ten million particles over 30 days of
    600 s and three million over 12 h of 2 s pass; ten million over ten steps of a weighted sum
    over depths to 6000 m are refused.

    Mutant: a default quantum of ``mass_max_kg * 2**-36`` -> red (the first case is refused)."""
    from kelp.statistics.base import Accumulator, check_headroom
    module = shaped(FLAT, **BARE, mass_max_kg=2.0)
    term = int(np.rint(2.0 / module._mass_quantum()))
    assert term == 16777216

    def room(particles, steps, largest):
        check_headroom([("b", Accumulator("weight", 1, largest))], run_particles=particles,
                       run_steps=steps, scope_particles=particles, scope_steps=steps)
        return round(2 ** 63 / (particles * steps * largest), 3)
    assert room(10 ** 7, 4320, term) == 12.726
    assert room(3 * 10 ** 6, 21600, term) == 8.484
    with pytest.raises(ValueError):
        room(10 ** 7, 10, 6000 * term)
    assert round(2 ** 63 / (10 ** 7 * 10 * 6000 * term), 3) == 0.916


# ---------------------------------------------------------------------------
# the masses and the quantum the configuration accepts
# ---------------------------------------------------------------------------

def test_quantum_bound():
    """A mass in quanta must come back from its float64 mass: up to ``2**51`` quanta for any
    quantum, up to ``2**53`` for a power of two.  At ``2**52 + 1`` quanta the evaporation of all
    of them leaves exactly 0 kg.

    Mutants: the bound ``2**53`` for every quantum -> red; the evaporated quanta without the limit
    ``Q0`` -> red (a mass of -1 quantum)."""
    q, top = 0.3, 2 ** 51
    n = np.arange(top - 2 ** 21, top, dtype=np.float64)
    np.testing.assert_array_equal(np.rint(n * q / q), n)
    beyond = np.arange(2 * top - 10000, 2 * top, dtype=np.float64)
    assert (np.rint(beyond * q / q) != beyond).any()            # why the bound is there

    check(shaped(mass_quantum_kg=q, mass_max_kg=(top - 1) * q))
    assert refused(check, shaped(mass_quantum_kg=q, mass_max_kg=top * q)) == (
        "mass_quantum_kg 0.3: mass_max_kg / mass_quantum_kg is 2.3e15 quanta; valid: below 2**51 "
        "quanta for a quantum that is not a power of two (the mass in quanta must round-trip "
        "exactly through the float64 mass)")
    p = 2.0 ** -20
    check(shaped(mass_quantum_kg=p, mass_max_kg=(2 ** 53 - 1) * p))
    assert refused(check, shaped(mass_quantum_kg=p, mass_max_kg=2 ** 53 * p)) == (
        "mass_quantum_kg 9.5367431640625e-07: mass_max_kg / mass_quantum_kg is 9e15 quanta; "
        "valid: below 2**53 quanta (the mass in quanta must round-trip exactly through the "
        "float64 mass)")

    q0 = 2.0 ** 52 + 1.0
    assert math.floor(q0 * 1.0 + 0.5) == q0 + 1.0               # the rounded sum is one too many
    got = step("oil_stage2_v1_surface", evap_scheme=0.0, oil_q0=q0, oil_f_evap=1.0, q=p)
    assert np.float64(got["oil_mass"]).tobytes() == np.float64(0.0).tobytes()
    assert got["oil_mass_evap"] == q0 * p and np.rint(got["oil_mass_evap"] / p) == q0


def test_particle_mass_with_weights():
    """With a weight column ``particle_mass_kg`` has no effect: seed masses up to 0.5 kg with
    ``mass_max_kg: 0.5`` are accepted beside its default of 1 kg, and ``oil_mass`` starts within
    the maximum.

    Mutant: ``particle_mass_kg <= mass_max_kg`` checked beside a weight column -> red."""
    module = shaped(mass_max_kg=0.5)
    pf = check(module, masses=[0.25, 0.5, 0.1])
    assert module.properties()[0].initial == 0.5
    assert any("max 0.5 kg (16777216 quanta); 3 seed masses 0.1-0.5 kg" in n for n in pf.notes)


SEED_ROWS = {
    "zero": ([0.5, 0.0, 0.0], {}, "release mass 0.0 kg at seed row 2 (2 of 3 release masses) is "
                                  "not a mass; valid: a finite number > 0 (kg)"),
    "negative": ([-1.0], {}, "release mass -1.0 kg at seed row 1 (1 of 1 release masses) is not a "
                             "mass; valid: a finite number > 0 (kg)"),
    "nan": ([0.5, math.nan], {}, "release mass nan kg at seed row 2 (1 of 2 release masses) is "
                                 "not a mass; valid: a finite number > 0 (kg)"),
    "inf": ([math.inf], {}, "release mass inf kg at seed row 1 (1 of 1 release masses) is not a "
                            "mass; valid: a finite number > 0 (kg)"),
    "above": ([1.0, 1.5, 1.25], {}, "release mass 1.5 kg at seed row 2 (2 of 3 release masses) is "
                                    "above mass_max_kg 1.0; valid: at most mass_max_kg"),
    "no quantum": ([1.0, 1e-8], {}, "release mass 1e-08 kg at seed row 2 (1 of 2 release masses) "
                                    "rounds to 0 quanta of 5.960464477539063e-08 kg; valid: more "
                                    "than half of mass_quantum_kg"),
    "rounded up": ([0.5, 1.0], {"mass_quantum_kg": 0.6},
                   "release mass 1.0 kg at seed row 2 (1 of 2 release masses) is 1.2 kg in whole "
                   "quanta of 0.6 kg, above mass_max_kg 1.0; valid: mass_max_kg a whole number of "
                   "quanta"),
}


@pytest.mark.parametrize("name", SEED_ROWS)
def test_seed_mass_rows(name):
    """Each release mass the quanta cannot hold is refused, naming the first seed row and how many
    there are.

    Mutants: each of the four checks dropped -> red; the last row named -> red."""
    masses, change, text = SEED_ROWS[name]
    assert refused(check, shaped(mass_max_kg=1.0, **change), masses=masses) == text


def test_mass_rows():
    """The settings: the mass and the quantum have to be above 0, at most ``2**53`` quanta, and
    the mass of a run without a weight column at most ``mass_max_kg``; a weight column needs
    ``mass_max_kg``, and an explicit 1.0 is told from an omitted one.

    Mutants: the omitted ``mass_max_kg`` filled in by the parser -> red; the check of
    ``particle_mass_kg`` dropped -> red; the size of the default quantum not checked -> red."""
    accepted = shaped(mass_max_kg=1.0)
    check(accepted, masses=[0.5, 1.0, 0.75])
    assert refused(check, shaped(), masses=[0.5, 1.0]).startswith(
        "mass_max_kg is required with a weight column in the seed file")
    assert shaped(mass_max_kg=50.0)._mass_quantum() == 50.0 * Q24
    check(shaped(mass_max_kg=50.0), masses=[0.5, 50.0])

    assert refused(shaped, particle_mass_kg=0.0) == (
        "particle_mass_kg: 0.0; valid: a finite number > 0 (kg)")
    assert refused(shaped, particle_mass_kg=math.nan) == (
        "particle_mass_kg: nan; valid: a finite number > 0 (kg)")
    assert refused(shaped, mass_quantum_kg=0.0).startswith(
        "mass_quantum_kg: 0.0; valid: a finite number of kg >= 2.2250738585072014e-308")
    assert refused(check, shaped(mass_max_kg=1.0, mass_quantum_kg=1e-17)) == (
        "mass_quantum_kg 1e-17: mass_max_kg / mass_quantum_kg is 1e17 quanta; valid: below 2**51 "
        "quanta for a quantum that is not a power of two (the mass in quanta must round-trip "
        "exactly through the float64 mass)")
    assert refused(check, shaped(particle_mass_kg=2.0, mass_max_kg=1.0)) == (
        "particle_mass_kg 2.0 is above mass_max_kg 1.0; valid: at most mass_max_kg")
    assert refused(check, shaped(mass_max_kg=1.0, mass_quantum_kg=0.6)) == (
        "particle_mass_kg 1.0 is 1.2 kg in whole quanta of 0.6 kg, above mass_max_kg 1.0; valid: "
        "mass_max_kg a whole number of quanta")
    assert refused(check, shaped(particle_mass_kg=1e-8, mass_max_kg=1.0)).startswith(
        "particle_mass_kg 1e-08 rounds to 0 quanta of 5.96")
    for change, key in (({"particle_mass_kg": 1e-303}, "particle_mass_kg"),
                        ({"mass_max_kg": 1e-303, "particle_mass_kg": 1e-303}, "mass_max_kg")):
        assert refused(check, shaped(**change)).startswith(
            f"{key} 1e-303: the default mass_quantum_kg ({key} * 2**-24) is ")


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def _slick_run(folder, *, seeds, weights=None, n_steps=2, **settings):
    """A 2-D run of a slick that reads no stream; with ``weights`` also a weighted budget by
    status in one window per step."""
    raw = section(**{**BARE, **settings})
    path = _run_config(folder, raw, seeds=seeds, n_steps=n_steps)
    doc = yaml.safe_load(path.read_text())
    del doc["data"]["aux_streams"]
    if weights is not None:
        doc["statistics"] = {
            "windows": {"w": {"every_days": 600.0 / 86400.0}}, "weights": weights,
            "items": [{"name": "b", "type": "budget", "window": "w", "by": ["window"],
                       "weighted": True}]}
    path.write_text(yaml.safe_dump(doc))
    return path


def test_statistics_weights_of_a_run(tmp_path):
    """The quantum ``kelp info`` prints is the one ``statistics.weights`` takes beside
    ``property: oil_mass``; one 10 % off, another maximum, another unit and no unit are refused, by
    ``kelp info`` and before any output of the run.

    Mutants: the comparison of the quantum, of the maximum or of the unit dropped -> red."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    seeds = [(5.0, 5.0, 0.0, 0.0, 0.1), (5.1, 5.0, 0.0, 0.0, 2.0)]
    plain = _info(_slick_run(tmp_path / "plain", seeds=seeds, mass_max_kg=2.0))
    q = float(re.search(r"mass: quantum (\S+) kg", plain).group(1))
    good = {"property": "oil_mass", "quantum": q, "max": 2.0, "units": "kg"}
    assert "oil_mass" in _info(_slick_run(tmp_path / "good", seeds=seeds, weights=good,
                                          mass_max_kg=2.0))
    valid = "valid: the same value (kelp info prints it)"
    for i, (change, text) in enumerate((
            ({"quantum": 1.1 * q}, f"quantum {1.1 * q!r} differs from the oil mass quantum {q!r}; "
                                   + valid),
            ({"max": 1.5}, "max 1.5 differs from the oil mass_max_kg 2.0; " + valid),
            ({"units": "g"}, "units g; valid: kg (oil_mass is in kg)"),
            ({"units": None}, "units None; valid: kg (oil_mass is in kg)"))):
        weights = {k: v for k, v in {**good, **change}.items() if v is not None}
        cfg = _slick_run(tmp_path / str(i), seeds=seeds, weights=weights, mass_max_kg=2.0)
        text = "modules.oil: statistics.weights." + text
        assert info_error(cfg) == text
        assert refused(run_tracking, load_config(str(cfg))) == text
        assert not (tmp_path / str(i) / "out.nc").exists()


def test_seed_masses_of_a_run(tmp_path):
    """A seed file with a mass above ``mass_max_kg`` is refused by ``kelp info`` and by the run
    before any output, naming the row; without seeds ``kelp info`` checks ``particle_mass_kg``."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    seeds = [(5.0, 5.0, 0.0, 0.0, 1.0), (5.1, 5.0, 0.0, 0.0, 2.0)]
    cfg = _slick_run(tmp_path / "a", seeds=seeds, mass_max_kg=1.0)
    text = ("modules.oil: release mass 2.0 kg at seed row 2 (1 of 2 release masses) is above "
            "mass_max_kg 1.0; valid: at most mass_max_kg")
    assert info_error(cfg) == text
    assert refused(run_tracking, load_config(str(cfg))) == text
    assert not (tmp_path / "a" / "out.nc").exists()
    cfg = _slick_run(tmp_path / "b", seeds=seeds, mass_max_kg=1.0, particle_mass_kg=2.0)
    doc = yaml.safe_load(cfg.read_text())
    del doc["data"]["inicloud"]
    cfg.write_text(yaml.safe_dump(doc))
    assert info_error(cfg).startswith("modules.oil: particle_mass_kg 2.0 is above")


def test_delayed_release_masses(tmp_path):
    """Thirty particles with seed masses, a third released at each of steps 0, 3 and 7, and
    statistics weighted by ``oil_mass``: before its release a particle counts with the quanta it
    will carry, so the sum over all statuses is ``sum(rint(m/q))`` at every step end while nothing
    evaporates, ties included; with evaporation the sum and the evaporated quanta are that total.

    Mutant: the released quanta by ``floor(m/q + 1/2)`` -> red (a mass of 2.5 quanta)."""
    from kelp.statistics.read import open_statistics
    q = 0.25
    masses = np.array([2.5 * q, 3.5 * q, 1.0, 1.1, 0.3, 2.0] * 5)
    quanta = np.rint(masses / q)
    assert quanta[:2].tolist() == [2.0, 4.0]
    seeds = [(4.8 + 0.01 * i, 5.0, 0.0, 600.0 * (0, 3, 7)[i % 3], m)
             for i, m in enumerate(masses.tolist())]
    weights = {"property": "oil_mass", "quantum": q, "max": 2.0, "units": "kg"}
    for law, change in (("none", {"evaporation": "none"}), ("fingas", {"pct_d": 60.0})):
        cfg = _slick_run(tmp_path / law, seeds=seeds, weights=weights, n_steps=12,
                         mass_max_kg=2.0, mass_quantum_kg=q, **change)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = sd.run(cfg)
        t = sd.traj(out["traj"])
        (store,) = (tmp_path / law).glob("*_stats.zarr")
        weight = open_statistics(str(store)).items["b"]["weight"]
        by_step = weight.transpose("window", "status").values / q      # stored in kg
        evaporated = np.rint(np.nan_to_num(t["oil_mass_evap"]) / q).sum(axis=0)
        assert by_step.shape[0] == 12 and np.count_nonzero(by_step[:3, 0]) == 3
        np.testing.assert_array_equal(by_step.sum(axis=1) + evaporated[-12:], quanta.sum())
        assert bool(evaporated[-1] > 0) is (law == "fingas")
        np.testing.assert_array_equal(
            np.rint((t["oil_mass"][:, -1] + t["oil_mass_evap"][:, -1]) / q), quanta)
