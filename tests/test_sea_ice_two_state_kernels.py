"""The kernels of two-state sea ice (``modules.sea_ice``, ``mode: two_state``) and of the
diagnostics, called through the generated drivers of a step's last stages.

:class:`Steps` runs, for a handful of particles, what a run does after its integrator: the
beaching outcome (given by the test), the ``post_step`` kernel, the status resolution with the
module's proposal and any other the test adds, and the ``post_resolve`` kernel.  The concentration,
the ice speed and the masks are given per step, so every expected step index, status, depth and
count is exact.  The expected values are those of the published rules' reference model, or follow
from the rule by hand; each test names the change of the module that turns it red.

The states: water (``ALIVE``, or ``SURFACED`` for another reason than ``FROZEN_IN``), ice
(``SURFACED`` / ``FROZEN_IN`` or ``BEACHED`` / ``LANDFAST``), other (everything else).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.api import RunShape
from kelp.core.particles import ParticleState
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.engine.column import (make_lock_step, make_post_step, make_resolve_step,
                                make_steps)
from kelp.engine.preflight import preflight_modules
from kelp.engine.status import StatusProposal, resolve_state
from kelp.modules import sea_ice

DAY, HOUR = 86400.0, 3600.0
WATER = (int(S.ALIVE), int(R.NONE))
SLICK = (int(S.SURFACED), int(R.SURFACE_HIT))
FROZEN = (int(S.SURFACED), int(R.FROZEN_IN))
FAST = (int(S.BEACHED), int(R.LANDFAST))
STRANDED = (int(S.BEACHED), int(R.NONE))
LOST = (int(S.OUTSIDE), int(R.INTERPOLATION_FAILED))
DEAD = (int(S.RETIRED), int(R.MORTALITY))
MELTED_AWAY = (int(S.RETIRED), int(R.ICE_ABSENT))
UNBORN = (int(S.NOT_RELEASED), int(R.NONE))
EXPIRED = (int(S.EXPIRED), int(R.NONE))
CLOCK = ("seconds since 2005-06-01 00:00:00", "standard")
COUNTS = ("ice_entries", "ice_releases", "ice_forced_releases", "ice_deferred_entries",
          "ice_deferred_releases", "landfast_entries", "landfast_exits", "water_to_other",
          "ice_to_other", "other_to_water")


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    """One folder of generated drivers for the file: equal kernels are compiled once."""
    return tmp_path_factory.mktemp("drivers")


def _resolved(settings, *, vertical, time_dir, dt, depth, levels):
    """The preflighted module of a run, as ``run_tracking`` resolves it."""
    from tests.test_module_hooks import _context
    source = settings.get("thickness_source")
    roles = ("u", "v", "conc") + (() if source is None else (source,))
    pure = settings.get("mode", "pure") == "pure"
    facts = RunFacts(backend="numba", mesh="fesom2", vertical=vertical, integrator="rk4",
                     diffusion="off", composition=None, time_dir=time_dir,
                     uv_interp="barycentric", clock_declared=True, var_uv_set=True,
                     aux_streams=() if pure else (("ice", "fesom2", roles),))
    resolved = registry.resolve_modules({"sea_ice": settings}, facts)
    context, _calls = _context(vertical=vertical, z_levels=np.asarray(levels), depth=depth, dt=dt,
                               time_dir=time_dir, time_units=CLOCK[0], calendar=CLOCK[1])
    return preflight_modules(resolved, context)


class Steps:
    """The last stages of a run's steps for ``n`` particles.

    ``settings``: the ``modules.sea_ice`` section; ``start``: each particle's pair before the
    first step; ``depth``: the bed depth of each particle's nearest node; ``z``: the depth of
    each particle."""

    def __init__(self, folder, settings, *, n=1, start=WATER, vertical="2d", dt=DAY, time_dir=1.0,
                 depth=1000.0, z=0.0, levels=(0.0, 10.0, 25.0, 5000.0), release_step=None, lon=0.0,
                 lat=0.0):
        self.dt, self.time_dir, self.g, self.n = dt, time_dir, 0, n
        self.bed = np.broadcast_to(np.asarray(depth, dtype=np.float64), (n,)).copy()
        self.resolved = _resolved(settings, vertical=vertical, time_dir=time_dir, dt=dt,
                                  depth=self.bed, levels=levels)
        mesh = SimpleNamespace(sides=None, depth=self.bed, z_levels=np.asarray(levels, dtype=np.float64),
                               sigma=np.asarray(levels, dtype=np.float64),
                               metadata={"node_is_cell": True},     # every node is a cell: no elements
                               vertical_coord="zlevel", rotation=None)
        numerics = SimpleNamespace(dt=dt, integrator="rk4", w_interp="nearest", Dmin=1.0,
                                   z0b_min=1e-3, diffusion=SimpleNamespace(seed=1))
        self.post = make_post_step(self.resolved, mesh, numerics, folder, epoch=CLOCK)
        self.book = make_resolve_step(self.resolved, mesh, numerics, folder)
        pairs = np.broadcast_to(np.asarray(start, dtype=np.int8), (n, 2))

        def full(x):
            return np.broadcast_to(np.asarray(x, dtype=np.float64), (n,)).copy()
        self.state = ParticleState(
            lon=full(lon), lat=full(lat), z=full(z), status=pairs[:, 0].copy(),
            failure_reason=pairs[:, 1].copy(), nearest_node=np.arange(n, dtype=np.int32),
            **({} if release_step is None
               else {"release_step": np.full(n, release_step, dtype=np.int32)}))
        (module,) = self.resolved.modules
        self.state = self.state.replace(extras={
            p.name: np.full(n, p.initial, dtype=p.dtype) for p in module.properties})

    def step(self, *, conc=0.9, speed=0.0, am=0.0, end_am=0.0, coastal=0.0, hook=None,
             begin=None, z=None, lon=None, others=(), **ice):
        """One step: ``conc`` (NaN: not valid) and ``speed`` at the step end, ``am`` / ``end_am``
        the all-masked flags of the step and of its end; ``begin`` the pair after release and
        expiry (default: that of the last step), ``hook`` the pair after the beaching hook
        (default: ``begin``); ``z`` / ``lon`` the position after the step; ``others`` proposals
        ``(status, reason, depth or None)`` of other sources.  Further ice inputs by name."""
        n = self.n

        def full(x):
            return np.broadcast_to(np.asarray(x, dtype=np.float64), (n,)).copy()
        conc = full(conc)
        valid = np.isfinite(conc)
        inputs = {"ice_conc": np.where(valid, conc, 0.0), "ice_conc_ok": valid.astype(float),
                  "ice_speed": full(speed), "ice_all_masked": full(am),
                  "ice_end_all_masked": full(end_am), "coastal": full(coastal),
                  "ice_conc0": full(0.0), "ice_conc0_ok": full(0.0), "ice_outside": full(0.0),
                  "ice_thick": full(0.0), "ice_thick_ok": full(0.0), "ice_thick0": full(0.0),
                  "ice_thick0_ok": full(0.0)}
        inputs.update({k: full(v) for k, v in ice.items()})
        state = self.state
        base = state.status, state.failure_reason

        def pair(p):
            a = np.broadcast_to(np.asarray(p, dtype=np.int8), (n, 2))
            return a[:, 0].copy(), a[:, 1].copy()
        begun = base if begin is None else pair(begin)
        now = begun if hook is None else pair(hook)
        moved = {k: full(v) for k, v in (("z", z), ("lon", lon)) if v is not None}
        state = state.replace(status=now[0], failure_reason=now[1], **moved)
        clock = dict(g=self.g, time_dir=self.time_dir, real_id=0, particle_offset=0, ice=inputs)
        proposals, writes = self.post.step(
            state, begun[0], begun[1], vel=None, vel_next=None, dt_to_next=None, recon=None,
            step_len=self.dt, sigma_eta_start=None, sigma_eta_end=None,
            t_n=self.g * self.dt * self.time_dir, **clock)
        (self.proposed,) = proposals
        state = state.with_extras(**writes)
        for status, reason, depth in others:
            proposals += (StatusProposal(
                status=np.full(n, status, dtype=np.int8), reason=np.full(n, reason, dtype=np.int8),
                z_override=None if depth is None else full(depth)),)
        state = resolve_state(state, begun[0], proposals)
        if self.book is not None:
            state = state.with_extras(**self.book.run(
                state, base[0], base[1], begun[0], begun[1],
                t_end=(self.g + 1) * self.dt * self.time_dir, dt=self.dt, **clock))
        self.state = state
        self.g += 1
        return self

    @property
    def pairs(self):
        return [(int(s), int(r)) for s, r in zip(self.state.status, self.state.failure_reason)]

    @property
    def pair(self):
        return self.pairs[0]

    def __getitem__(self, name):
        return self.state.extras[name][0].item()

    def counts(self):
        """The counts that are not 0."""
        return {k: self[k] for k in COUNTS if self[k] != 0}


def _two(**kw):
    return {"mode": "two_state", "stream": "ice", "counts": True, **kw}


def _streaks(run):
    return tuple(run[k] for k in ("ice_entry_streak", "ice_free_streak", "landfast_streak",
                                  "release_streak"))


# ---------------------------------------------------------------------------
# the lock
# ---------------------------------------------------------------------------

def test_lock_per_pair(folder):
    """``sea_ice_lock``: ``(alpha, kh_scale) = (1, 0)`` for frozen-in particles, ``(0, 1)`` for
    every other mobile one, a slick included; the kernel itself gives ``(1, 0)`` for ``LANDFAST``
    too, which the run's lock never asks (the particle does not move).

    Mutants: the lock on every ``SURFACED`` particle -> red (the slick); ``kh_scale`` 1 in ice
    -> red."""
    run = Steps(folder, _two(), n=6)
    lock = make_lock_step(run.resolved, folder)
    pairs = (WATER, SLICK, FROZEN, FAST, STRANDED, (int(S.SURFACED), 0))
    status = np.array([p[0] for p in pairs], dtype=np.int8)
    reason = np.array([p[1] for p in pairs], dtype=np.int8)
    alpha, kh = lock.run(run.state, status, reason, t=0.0, g=0, dt=DAY, time_dir=1.0, real_id=0,
                         particle_offset=0)
    assert alpha.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
    assert kh.tolist() == [1.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    assert [sea_ice.sea_ice_lock(*p) for p in pairs] == [
        (0.0, 1.0), (0.0, 1.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 1.0)]


@pytest.mark.parametrize("vertical,z", [("2d", 0.0), ("z_level", 30.0)])
def test_init_state_kernel(folder, vertical, z):
    """``initial_state: ice``: every particle of the mask starts frozen in at the surface; one
    that is not yet released keeps its pair and depth until it is.

    Mutant: the initial state is water -> red."""
    assert sea_ice.sea_ice_init_state(0) == FROZEN
    run = Steps(folder, _two(initial_state="ice"), n=2, start=[WATER, UNBORN], vertical=vertical,
                z=z)
    mesh = SimpleNamespace(sides=None, z_levels=np.array([0.0, 10.0, 25.0, 5000.0]), rotation=None)
    numerics = SimpleNamespace(diffusion=SimpleNamespace(seed=1))
    init, _column = make_steps(run.resolved, mesh, numerics, folder,
                               seed_columns={}, epoch=CLOCK)
    clock = dict(g=0, t=0.0, dt=DAY, time_dir=1.0, real_id=0, particle_offset=0)
    run.state = init.run(run.state, np.array([True, False]), **clock)
    assert run.pairs == [FROZEN, UNBORN]
    assert run.state.z.tolist() == [0.0, z]
    run.state = run.state.replace(status=np.array([FROZEN[0], WATER[0]], dtype=np.int8))
    run.state = init.run(run.state, np.array([False, True]), **clock)
    assert run.pairs == [FROZEN, FROZEN]
    assert run.state.z.tolist() == [0.0, 0.0]


# ---------------------------------------------------------------------------
# thresholds
# ---------------------------------------------------------------------------

def test_thresholds_inclusive(folder):
    """The entry test is ``A_p >= A_in`` and the ice test ``A_p >= A_out``, both inclusive; a
    concentration that is not valid is not ice: entry at 0.40, 0.40 - 1e-12, not valid, 0.9 ->
    in, out, out, in; ice-free at 0.15, 0.15 - 1e-12, not valid, 0.9 -> no, yes, yes, no.

    Mutants: ``>`` at ``A_in`` -> red (0.40 stays out); ``>`` at ``A_out`` -> red (0.15 is
    released); the validity ignored at the entry or at the release
    -> red."""
    concs = [0.40, 0.40 - 1e-12, math.nan, 0.9]
    run = Steps(folder, _two(), n=4).step(conc=concs)
    assert run.pairs == [FROZEN, WATER, WATER, FROZEN]
    concs = [0.15, 0.15 - 1e-12, math.nan, 0.9]
    run = Steps(folder, _two(), n=4, start=FROZEN).step(conc=concs)
    assert run.pairs == [FROZEN, WATER, WATER, FROZEN]
    # the validity alone decides, whatever the value beside it
    for start in (WATER, FROZEN):
        run = Steps(folder, _two(), start=start).step(ice_conc=0.9, ice_conc_ok=0.0)
        assert run.pair == WATER


# ---------------------------------------------------------------------------
# switch sequences
# ---------------------------------------------------------------------------

def _zigzag(k):
    """The concentration at 541 km after step ``k`` (6 h), 0.5 + (edge - x) / 400 km, for an ice
    edge going between 515 and 485 km from day to day."""
    d = k * 0.25
    day = math.floor(d)
    a = d - day
    e0, e1 = (515.0, 485.0) if day % 2 == 0 else (485.0, 515.0)
    return min(max(0.5 + ((1.0 - a) * e0 + a * e1 - 541.0) / 400.0, 0.0), 1.0)


@pytest.mark.parametrize("settings,entries,releases,first,deferred", [
    ({"A_out": 0.40}, 31, 30, (1, 2, 7, 10, 15, 18), (0, 0)),
    ({"A_out": 0.40, "N_res_water": 8, "N_res_ice": 8}, 10, 10, (8, 18, 31, 42, 55, 66),
     (31, 50)),
    ({}, 1, 0, (1,), (0, 0)),
    ({"A_out": 0.40, "n_in": 3, "N_out": 4}, 29, 29, (9, 13, 17, 21, 25, 29), (0, 0)),
], ids=["one_threshold", "residence", "hysteresis", "streaks"])
@pytest.mark.filterwarnings("ignore:modules.sea_ice. A_in equals A_out")
def test_switch_sequences(folder, settings, entries, releases, first, deferred):
    """A particle at rest under an ice edge that oscillates around it, 240 steps of 6 h: the step
    numbers (from 1) of the first switches, entries and releases in turn, the numbers of both and
    of the deferred ones.

    Mutants: ``res > N_res`` for ``>=`` -> red (every row); ``res`` not reset at a switch -> red
    (residence); ``n_in`` or ``N_out`` ignored -> red (streaks); a deferral not counted -> red."""
    run = Steps(folder, _two(**settings), dt=6 * HOUR)
    switches, before = [], WATER
    for k in range(1, 241):
        run.step(conc=_zigzag(k))
        if run.pair != before:
            switches.append(k)
            assert run["ice_entry_n" if run.pair == FROZEN else "ice_exit_n"] == k
        before = run.pair
    assert tuple(switches[:len(first)]) == first
    assert len(switches) == entries + releases
    assert (run["ice_entries"], run["ice_releases"]) == (entries, releases)
    assert (run["ice_deferred_entries"], run["ice_deferred_releases"]) == deferred
    assert run["ice_forced_releases"] == 0


@pytest.mark.parametrize("n_res_ice,out,x_out,x_end,deferred", [
    (1, 207, 92.20, 127.84, 0), (168, 211, 83.56, 114.88, 4)], ids=["defaults", "residence"])
def test_moving_edge(folder, n_res_ice, out, x_out, x_end, deferred):
    """An ice edge that advances and retreats over a particle drifting with 0.05 m/s in the water
    and -0.10 m/s in the ice (60 days, 6 h steps, from 400 km): entry at step 43 at 446.44 km;
    release at step 207 at 92.20 km, or with 42 days of residence at step 211 at 83.56 km after
    4 deferrals.  The position is the booked one (here lon = x / 1000 km).

    Mutant: the entry booked at ``g`` -> red (42)."""
    run = Steps(folder, _two(N_res_ice=n_res_ice), dt=6 * HOUR, lat=7.0)
    x = 400.0
    for k in range(1, 241):
        x += (-0.10 if run.pair == FROZEN else 0.05) * 21.6
        d = 0.25 * k
        edge = 300.0 + 10.0 * d if d <= 30.0 else 1500.0 - 30.0 * d
        run.step(conc=min(max(0.5 + (edge - x) / 400.0, 0.0), 1.0), lon=x / 1000.0)
    assert (run["ice_entry_n"], run["ice_exit_n"]) == (43, out)
    assert run["ice_entry_lon"] == pytest.approx(0.44644, abs=1e-9)
    assert run["ice_exit_lon"] == pytest.approx(x_out / 1000.0, abs=1e-9)
    assert (run["ice_entry_lat"], run["ice_exit_lat"]) == (7.0, 7.0)
    assert x == pytest.approx(x_end, abs=1e-9)
    assert run.counts() == {"ice_entries": 1, "ice_releases": 1,
                            **({"ice_deferred_releases": deferred} if deferred else {})}


# ---------------------------------------------------------------------------
# the resolution with other proposals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("begin,hook,conc,others,want", [
    (SLICK, None, 0.9, [(1, 0, 1.5)], FROZEN),
    (WATER, None, 0.9, [(6, 3, 0.0)], FROZEN),
    (FROZEN, None, 0.0, [(2, 0, None)], STRANDED),
    (FROZEN, None, 0.0, [(3, 1, None)], LOST),
    (MELTED_AWAY, None, 0.9, [], MELTED_AWAY),
    (FROZEN, STRANDED, 0.0, [], STRANDED),
    (FROZEN, None, 0.0, [(6, 3, 0.0)], FROZEN),
    (FAST, None, 0.9, [(2, 0, None)], FAST),
    (FROZEN, None, 0.9, [(2, 0, None)], FAST),
], ids=list("abcdefghi"))
def test_resolution(folder, begin, hook, conc, others, want):
    """The module's proposal beside another one: a slick and a buoyant re-entrainment; an entry
    and a surface hit; a release against a stranding, a loss, a stranding by the beaching hook and
    a surface hit; an entry of a retired particle (none); ``LANDFAST`` against a stranding, held
    and just reached (``n_fast: 1``).  Where the resolved depth is that of a particle at the
    surface it is 0.

    Mutant: the entry with the reason ``SURFACE_HIT`` -> red (a, b)."""
    run = Steps(folder, _two(landfast=True, landfast_gate="none", n_fast=1), start=begin,
                vertical="z_level", z=0.0)
    run.step(conc=conc, hook=hook, others=others)
    assert run.pair == want
    if want == FROZEN:
        assert run.state.z[0] == 0.0


# ---------------------------------------------------------------------------
# the entrainment window and the depths
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("settings,z,depth,enters", [
    ({}, 4.0, 1000.0, True), ({}, 15.0, 1000.0, False), ({}, 10.0, 1000.0, True),
    ({}, 10.000000000000002, 1000.0, False),
    ({"H_entrain": 30.0}, 4.0, 25.0, True), ({"H_entrain": 30.0}, 4.0, 45.0, False),
    ({"H_entrain": 30.0}, 4.0, 30.0, True),
    ({"z_entrain": 0.0}, 0.0, 1000.0, True), ({"z_entrain": 0.0}, 0.5, 1000.0, False),
], ids=["4m", "15m", "at_window", "below_window", "bed25", "bed45", "at_gate", "zero_surface",
        "zero_below"])
def test_entrainment_window(folder, settings, z, depth, enters):
    """3-D: a particle enters from ``z <= z_entrain`` (10 m, the top layer) over a bed of at most
    ``H_entrain``, both inclusive, and goes to the surface; else it keeps its depth.

    Mutants: ``z < z_entrain`` -> red (at_window, zero_surface); the window ignored -> red (15m);
    ``H_p < H_entrain`` -> red (at_gate); the entry without the surface depth -> red (refused)."""
    run = Steps(folder, _two(**settings), vertical="z_level", z=z, depth=depth).step(conc=0.9)
    assert run.pair == (FROZEN if enters else WATER)
    assert run.state.z[0] == (0.0 if enters else z)


@pytest.mark.parametrize("counts", [False, True], ids=["no_counts", "counts"])
def test_entrainment_window_per_variant(folder, counts):
    """The 3-D kernels with and without the counts both keep a particle below the window out.

    Mutant: the window dropped in either kernel -> red."""
    run = Steps(folder, _two(counts=counts), n=2, vertical="z_level", z=[4.0, 15.0])
    assert run.step(conc=0.9).pairs == [FROZEN, WATER]


def test_gate_reads_nearest_node(folder):
    """``H_entrain`` tests the bed depth of the particle's nearest node: of two particles, the one
    whose nearest node is 25 m deep enters and the one at 45 m does not (a depth interpolated
    between them, 33 m, would keep both out).

    Mutant: the gate ignored -> red (the second enters)."""
    run = Steps(folder, _two(H_entrain=30.0), n=2, vertical="z_level", z=4.0, depth=[25.0, 45.0])
    assert run.step(conc=0.9).pairs == [FROZEN, WATER]


@pytest.mark.parametrize("settings,bed,z", [
    ({}, 1000.0, 0.0), ({"z_release": 5.0}, 1000.0, 5.0), ({"z_release": 8.0}, 6.0, 6.0),
    ({"z_release": 8.0}, -3.0, 0.0)], ids=["surface", "5m", "bed", "dry"])
@pytest.mark.parametrize("forced", [False, True])
def test_release_depth(folder, settings, bed, z, forced):
    """A release goes to ``min(z_release, bed)``, forced or not; ``LANDFAST`` too.

    Mutants: ``z_release`` ignored -> red (5m); the bed ignored -> red (bed)."""
    for start, flags in ((FROZEN, {"am": 1.0}), (FAST, {"end_am": 1.0})):
        run = Steps(folder, _two(landfast=True, **settings), start=start, vertical="z_level",
                    depth=bed)
        run.step(conc=0.0, **(flags if forced else {}))
        assert (run.pair, run.state.z[0]) == (WATER, z)
        assert run["ice_forced_releases"] == int(forced)


def test_2d_has_no_window(folder):
    """2-D: every particle is in the entrainment window, whatever ``z`` holds, and the kernel
    proposes no depth.

    Mutant: the depth window applied in 2-D -> red."""
    run = Steps(folder, _two(), z=500.0).step(conc=0.9)
    assert (run.pair, run.state.z[0]) == (FROZEN, 500.0)
    assert np.isnan(run.proposed.z_override).all()


# ---------------------------------------------------------------------------
# the forced release
# ---------------------------------------------------------------------------

def test_forced_release_needs_no_residence(folder):
    """``N_res_ice: 100``, ice to day 5 and none from day 6: the release is wanted at step 6 and
    deferred; step 7 finds no ice node and releases at once.  With ``N_res_ice: 1`` step 6
    releases by the concentration.  A ``LANDFAST`` particle is released when its anchor has no ice
    node at the step end, not by the flag of the step; a frozen-in one not by the end flag.

    Mutants: the forced release waits for the residence -> red (step 7); no forced release at an
    anchor without ice -> red; the two flags swapped -> red."""
    run = Steps(folder, _two(N_res_ice=100), start=FROZEN)
    for k in range(1, 8):
        run.step(conc=1.0 if k <= 5 else 0.0, am=float(k >= 7), end_am=float(k >= 6))
        assert run.pair == (FROZEN if k < 7 else WATER), k
    assert run.counts() == {"ice_releases": 1, "ice_forced_releases": 1,
                            "ice_deferred_releases": 1}
    assert run["ice_exit_n"] == 7 and _streaks(run) == (0, 0, 0, 0)
    run = Steps(folder, _two(), start=FROZEN).step(conc=0.0, end_am=1.0)
    assert (run.pair, run.counts()) == (WATER, {"ice_releases": 1})
    fast = _two(N_res_ice=100, landfast=True, landfast_gate="none")
    run = Steps(folder, fast, start=FAST).step(conc=0.0, end_am=1.0)
    assert (run.pair, run["ice_forced_releases"], run["landfast_exits"]) == (WATER, 1, 1)
    run = Steps(folder, fast, start=FAST).step(conc=0.0, am=1.0)
    assert (run.pair, run.counts()) == (FAST, {"ice_deferred_releases": 1})


# ---------------------------------------------------------------------------
# LANDFAST
# ---------------------------------------------------------------------------

def _winter(k, *, moves_again):
    """Ice speed and concentration after day ``k``: slow on days 11-20 (or from 11 on),
    0.95 to day 30, then 0.10."""
    slow = 11 <= k <= 20 or (k > 20 and not moves_again)
    return 0.005 if slow else 0.05, 0.95 if k <= 30 else 0.10


@pytest.mark.parametrize("settings,moves_again,vanishes,coastal,depth,entry,back,forced", [
    ({"landfast_gate": "none"}, True, False, 0.0, 1000.0, 13, 21, 0),
    ({"landfast_gate": "none"}, False, False, 0.0, 1000.0, 13, None, 0),
    ({"landfast_gate": "none", "N_res_ice": 100}, False, True, 0.0, 1000.0, 13, None, 1),
    ({"landfast_gate": "depth"}, False, False, 0.0, 20.0, 13, None, 0),
    ({"landfast_gate": "depth"}, False, False, 0.0, 25.0, 13, None, 0),
    ({"landfast_gate": "depth"}, False, False, 0.0, 40.0, None, None, 0),
    ({}, False, False, 1.0, 1000.0, 13, None, 0),
    ({}, False, False, 0.0, 1000.0, None, None, 0),
], ids=["breaks_out", "released_at_anchor", "ice_vanishes", "bed20", "bed25", "bed40", "coast",
        "no_coast"])
def test_landfast(folder, settings, moves_again, vanishes, coastal, depth, entry, back, forced):
    """``n_fast: 3``, daily steps from ice: ``LANDFAST`` at step 13; ice that moves again (day 21)
    takes the particle back as ``FROZEN_IN``, not into the water; the end of the ice (day 31)
    releases it in every case, by force where the anchor has no ice node; the bed-depth gate
    (25 m, inclusive) and the coastal gate keep it moving.

    Mutants: the breakout to ``ALIVE`` -> red; the gate ignored -> red (bed40, no_coast);
    ``n_fast`` compared with ``>`` -> red (14); the release streak never counted -> red."""
    run = Steps(folder, _two(landfast=True, n_fast=3, **settings), start=FROZEN, depth=depth)
    seen = {}
    before = FROZEN
    for k in range(1, 35):
        speed, conc = _winter(k, moves_again=moves_again)
        gone = vanishes and k > 30
        run.step(conc=0.0 if gone else conc, speed=0.0 if gone else speed, coastal=coastal,
                 end_am=float(gone))
        if run.pair != before:
            seen[k] = run.pair
        before = run.pair
    want = {31: WATER}
    if entry is not None:
        want[entry] = FAST
    if back is not None:
        want[back] = FROZEN
    assert seen == want
    n = int(entry is not None)
    assert (run["landfast_entries"], run["landfast_exits"]) == (n, n)
    assert run["landfast_first_n"] == (entry if n else -1)
    assert (run["ice_entries"], run["ice_releases"]) == (0, 1)
    assert run["ice_forced_releases"] == forced


def test_landfast_entry_needs_the_frozen_pair(folder):
    """The step in which the ``LANDFAST`` streak would reach ``n_fast``: a particle the beaching
    hook stranded (``BEACHED`` / ``NONE``) is not entered and its streaks go to 0; with an
    all-masked stage beside it the release is proposed by force, loses to the stranding and is not
    counted, the ice-free streak 0; a clean step enters.  A release that waits for the residence
    keeps the streak of the moving anchor counting.

    Mutants: the entry tested on the step-start pair -> red; the ``LANDFAST`` rules skipped when a
    release is deferred -> red (the streak stays 0)."""
    settings = _two(landfast=True, landfast_gate="none", n_fast=2)

    def ready():
        run = Steps(folder, settings, start=FROZEN).step(conc=0.95, speed=0.0)
        assert _streaks(run) == (0, 0, 1, 0)
        return run
    assert ready().step(conc=0.95, speed=0.0).pair == FAST
    run = ready().step(conc=0.95, speed=0.0, hook=STRANDED)
    assert run.pair == STRANDED and _streaks(run) == (0, 0, 0, 0)
    assert run.proposed.status.tolist() == [0]
    assert run.counts() == {"ice_to_other": 1}
    run = ready().step(conc=0.05, speed=0.0, hook=STRANDED, am=1.0)
    assert run.pair == STRANDED and _streaks(run) == (0, 0, 0, 0)
    assert run.proposed.status.tolist() == [int(S.ALIVE)]
    assert run.counts() == {"ice_to_other": 1}
    # A_fast >= A_out, so a waiting release and packed ice exclude each other: what counts on is
    # the ice moving at the anchor, which takes the particle back before its release is allowed
    late = _two(landfast=True, landfast_gate="none", n_fast=2, release_steps=3, N_res_ice=100)
    run = Steps(folder, late, start=FAST)
    for k in (1, 2):
        run.step(conc=0.05, speed=0.3)
        assert (run.pair, _streaks(run)) == (FAST, (0, k, 0, k))
    assert run.step(conc=0.05, speed=0.3).pair == FROZEN
    assert run["ice_deferred_releases"] == 3


def test_landfast_off(folder):
    """Without ``landfast`` slow, packed ice does nothing."""
    run = Steps(folder, _two(), start=FROZEN)
    for _ in range(9):
        run.step(conc=0.95, speed=0.0, coastal=1.0)
    assert run.pair == FROZEN and _streaks(run) == (0, 0, 0, 0)


def test_landfast_thresholds(folder):
    """``LANDFAST`` needs ice slower than ``u_fast`` (0.01, excluded) with a valid concentration
    of at least ``A_fast`` (0.85, included); ice at ``u_fast`` or faster takes the particle back.

    Mutants: ``A_fast`` not tested -> red; ``<= u_fast`` at the entry -> red; ``> u_fast`` at the
    breakout -> red."""
    settings = _two(landfast=True, landfast_gate="none", n_fast=1, release_steps=1,
                    N_res_ice=100)
    u_fast = 0.01
    run = Steps(folder, settings, start=FROZEN).step(conc=0.95, speed=u_fast)
    assert run.pair == FROZEN
    concs = [0.85, 0.85 - 1e-12, 0.50]
    run = Steps(folder, settings, n=3, start=FROZEN).step(conc=concs, speed=0.0)
    assert run.pairs == [FAST, FROZEN, FROZEN]
    run = Steps(folder, settings, start=FROZEN).step(speed=0.0, ice_conc=0.95, ice_conc_ok=0.0)
    assert run.pair == FROZEN
    run = Steps(folder, settings, n=2, start=FAST).step(conc=0.95,
                                                        speed=[u_fast, u_fast - 1e-12])
    assert run.pairs == [FROZEN, FAST]


# ---------------------------------------------------------------------------
# booking
# ---------------------------------------------------------------------------

def test_booking_follows_the_outcome(folder):
    """Another proposal wins in the step of a switch: a stranding or a loss beats a forced release
    (step 7, no release counted, one deferral before); a death beats an entry, a ``LANDFAST`` entry
    (step 13) and the ``LANDFAST`` breakout (step 21, the entry and the exit counted).

    Mutants: the forced release, the entry or the ``LANDFAST`` entry counted when proposed -> red;
    the ``LANDFAST`` exit counted only into the ice -> red."""
    for other, end in (((2, 0, None), STRANDED), ((3, 1, None), LOST)):
        run = Steps(folder, _two(N_res_ice=100), start=FROZEN)
        for k in range(1, 8):
            run.step(conc=1.0 if k <= 5 else 0.0, am=float(k == 7),
                     others=[other] if k == 7 else [])
        assert run.pair == end
        assert run.counts() == {"ice_to_other": 1, "ice_deferred_releases": 1}
        assert run["ice_exit_n"] == -1 and math.isnan(run["ice_exit_lon"])
        assert run["ice_forced"] == 0 and run["ice_res_steps"] == 0
    run = Steps(folder, _two()).step(conc=0.9, others=[DEAD + (None,)])
    assert (run.pair, run.counts(), run["ice_entry_n"]) == (DEAD, {"water_to_other": 1}, -1)
    fast = _two(landfast=True, landfast_gate="none", n_fast=3)
    for step, counts in ((13, {"ice_to_other": 1}),
                         (21, {"ice_to_other": 1, "landfast_entries": 1, "landfast_exits": 1})):
        run = Steps(folder, fast, start=FROZEN)
        for k in range(1, step + 1):
            speed, conc = _winter(k, moves_again=True)
            run.step(conc=conc, speed=speed, others=[DEAD + (None,)] if k == step else [])
        assert (run.pair, run.counts()) == (DEAD, counts), step


@pytest.mark.parametrize("vertical", ["2d", "z_level"])
def test_waiting_switch_needs_its_state(folder, vertical):
    """An entry (and a release) that waits for a residence of 9 steps counts in the steps 1 and 2;
    in step 3 a death or a stranding is the outcome, and the count stays 2.  An entry that waits
    while the particle surfaces for another reason still waits in the water: 3.  The flag of the
    waiting switch is 0 after every step.

    Mutants: the wait counted when proposed -> red (3); the slick not taken for water -> red."""
    waits = _two(N_res_water=9, N_res_ice=9)
    for start, conc, name, end in ((WATER, 0.9, "ice_deferred_entries", "water_to_other"),
                                   (FROZEN, 0.1, "ice_deferred_releases", "ice_to_other")):
        for other in (DEAD, STRANDED):
            run = Steps(folder, waits, start=start, vertical=vertical)
            for k in (1, 2, 3):
                run.step(conc=conc, others=[other + (None,)] if k == 3 else [])
                assert run["ice_deferred"] == 0
            assert (run.pair, run.counts()) == (other, {name: 2, end: 1})
    run = Steps(folder, waits, vertical=vertical)
    for k in (1, 2, 3):
        run.step(conc=0.9, hook=SLICK if k == 3 else None)
    assert (run.pair, run.counts()) == (SLICK, {"ice_deferred_entries": 3})


@pytest.mark.parametrize("initial,begin,hook,conc,end,counts", [
    ("water", WATER, None, 0.0, WATER, {}),
    ("water", WATER, None, 0.9, FROZEN, {"ice_entries": 1}),
    ("water", WATER, LOST, 0.9, LOST, {"water_to_other": 1}),
    ("ice", FROZEN, None, 0.9, FROZEN, {}),
    ("ice", FROZEN, None, 0.0, WATER, {"ice_releases": 1}),
    ("ice", FROZEN, LOST, 0.9, LOST, {"ice_to_other": 1}),
], ids=["water", "water_enters", "water_lost", "ice", "ice_released", "ice_lost"])
def test_released_in_this_step(folder, initial, begin, hook, conc, end, counts):
    """A particle released in the step is compared with its initial state: its release is no
    switch, a switch or a loss in the same step is one.

    Mutant: the initial state ignored (always water) -> red (ice: an entry is booked)."""
    run = Steps(folder, _two(initial_state=initial), start=UNBORN)
    run.step(conc=conc, begin=begin, hook=hook)
    assert (run.pair, run.counts()) == (end, counts)
    assert run["ice_entry_n"] == (1 if "ice_entries" in counts else -1)
    assert run["ice_exit_n"] == (1 if "ice_releases" in counts else -1)


def test_expiry_and_return(folder):
    """An expiry at the step start leaves the ice (or the water) for a third state; a stranded
    particle washed back by the beaching hook returns to the water, clears its residence and may
    not enter in the step it returns in."""
    run = Steps(folder, _two(), start=FROZEN).step(begin=EXPIRED)
    assert (run.pair, run.counts()) == (EXPIRED, {"ice_to_other": 1})
    run.step()
    assert run.counts() == {"ice_to_other": 1}
    run = Steps(folder, _two(), start=WATER).step(conc=0.0).step(hook=STRANDED, conc=0.0)
    assert (run.pair, run["ice_res_steps"]) == (STRANDED, 0)
    run.step(hook=WATER, conc=0.9)
    assert (run.pair, run.counts()) == (WATER, {"water_to_other": 1, "other_to_water": 1})
    run.step(conc=0.9)
    assert (run.pair, run["ice_entry_n"], run["ice_res_steps"]) == (FROZEN, 4, 0)


def test_res_and_last_switch(folder):
    """``ice_res_steps`` counts the steps in the current state (``LANDFAST`` continues the ice);
    the entry and the exit keep the last switch, the first ``LANDFAST`` entry the first; positions
    are written at a switch only.

    Mutants: ``res`` reset by the ``LANDFAST`` entry -> red; the first entry overwritten -> red."""
    run = Steps(folder, _two(landfast=True, landfast_gate="none", n_fast=1))
    script = [(0.0, 0.3, WATER, 1), (0.9, 0.3, FROZEN, 0), (0.9, 0.0, FAST, 1),
              (0.9, 0.3, FROZEN, 2), (0.9, 0.0, FAST, 3), (0.0, 0.0, WATER, 0),
              (0.9, 0.3, FROZEN, 0)]
    for k, (conc, speed, pair, res) in enumerate(script, start=1):
        run.step(conc=conc, speed=speed, lon=float(k))
        assert (run.pair, run["ice_res_steps"]) == (pair, res), k
    assert (run["ice_entry_n"], run["ice_entry_lon"]) == (7, 7.0)
    assert (run["ice_exit_n"], run["ice_exit_lon"]) == (6, 6.0)
    assert (run["landfast_first_n"], run["landfast_first_lon"]) == (3, 3.0)
    assert run.counts() == {"ice_entries": 2, "ice_releases": 1, "landfast_entries": 2,
                            "landfast_exits": 2}


def test_variants_agree(folder):
    """Every choice of ``counts``, ``diagnostics`` and the thickness, 2-D and 3-D, gives the same
    pairs and the same values of every property they share, over a script with an entry, a
    ``LANDFAST`` spell, a forced release and a stranding.

    Mutant: two outputs of one variant swapped -> red."""
    script = [dict(conc=0.9, speed=0.3), dict(conc=0.9), dict(conc=0.9), dict(conc=0.9, speed=0.3),
              dict(conc=0.1, speed=0.3), dict(conc=0.0, am=1.0), dict(conc=0.9), dict(conc=0.95),
              dict(conc=0.9, hook=STRANDED), dict(conc=0.9, hook=WATER)]
    results = []
    for vertical in ("2d", "z_level"):
        for options in ({}, {"diagnostics": True},
                        {"diagnostics": True, "thickness_source": "thickness"}):
            for counts in (False, True):
                run = Steps(folder, {"mode": "two_state", "stream": "ice", "counts": counts,
                                     "landfast": True, "landfast_gate": "none", "n_fast": 2,
                                     "N_res_ice": 6, **options}, vertical=vertical)
                rows = []
                for k, step in enumerate(script):
                    run.step(lon=float(k), ice_thick=1.0 + k, ice_thick_ok=1.0, **step)
                    rows.append((run.pair, {n: run[n] for n in run.state.extras}))
                results.append(rows)
    full = results[-1]
    assert [r[0] for r in full] == [FROZEN, FROZEN, FAST, FROZEN, FROZEN, WATER, FROZEN, FROZEN,
                                    STRANDED, WATER]
    for rows in results:
        for (pair, props), (want, all_props) in zip(rows, full):
            assert pair == want
            np.testing.assert_equal(props, {n: all_props[n] for n in props})


# ---------------------------------------------------------------------------
# the diagnostics
# ---------------------------------------------------------------------------

def _pure(**kw):
    return {"conc_var": "a_ice", "diagnostics": True, **kw}


@pytest.mark.parametrize("two_state", [False, True], ids=["pure", "two_state"])
def test_diagnostics_uniform_fields(folder, two_state):
    """Daily records ``A = 0.9 - 0.01 d``, ``h = 1 + 0.1 d``, 20 steps of 6 h in ice: 432 000 s in
    ice, the smallest concentration 0.85 and the largest thickness 1.5 m; backward from day 5 to
    day 0 (step ends 4.75 d ... 0) 0.8525 and 1.475 m."""
    if two_state:
        settings = _two(initial_state="ice", backward="symmetric", diagnostics=True,
                        thickness_source="thickness")
    else:
        settings = _pure(thickness_var="h_ice")
    for direction, a_min, h_max in ((1.0, 0.85, 1.5), (-1.0, 0.8525, 1.475)):
        run = Steps(folder, settings, start=FROZEN if two_state else WATER, dt=6 * HOUR,
                    time_dir=direction)
        for k in range(1, 21):
            d = 0.25 * k if direction > 0 else 5.0 - 0.25 * k
            run.step(conc=0.9 - 0.01 * d, speed=0.1, ice_thick=1.0 + 0.1 * d, ice_thick_ok=1.0)
        assert run["ice_time_in"] == 432000.0
        assert run["ice_conc_min"] == pytest.approx(a_min, rel=1e-12)
        assert run["ice_thick_max"] == pytest.approx(h_max, rel=1e-12)


def test_diagnostics_two_state_rules(folder):
    """The time in ice counts a step that started in ice, moved with it and ended in ice or in the
    water: not the entry step, the release step, not an all-masked one, not one that ended
    stranded.  The samples count where the step ended in ice and are valid: the entry step, not
    the release step.

    Mutants: the time booked from the resolved state -> red; a stranding step counted -> red; the
    concentration sampled where the step only started in ice -> red."""
    settings = _two(diagnostics=True, thickness_source="volume", N_res_ice=100)
    got = lambda run: (run["ice_time_in"], run["ice_conc_min"], run["ice_thick_max"])
    run = Steps(folder, settings, dt=600.0).step(conc=0.3, ice_thick=9.0, ice_thick_ok=1.0)
    assert got(run) == (0.0, -1.0, -1.0)
    run.step(conc=0.9, ice_thick=2.0, ice_thick_ok=1.0)
    assert (run.pair, got(run)) == (FROZEN, (0.0, 0.9, 2.0))
    run.step(conc=0.5, ice_thick=7.0, ice_thick_ok=0.0)
    assert got(run) == (600.0, 0.5, 2.0)
    run.step(conc=math.nan, ice_thick=3.0, ice_thick_ok=1.0)
    assert (run.pair, got(run)) == (FROZEN, (1200.0, 0.5, 3.0))
    run.step(conc=0.05, am=1.0, ice_thick=9.0, ice_thick_ok=1.0)
    assert (run.pair, got(run)) == (WATER, (1200.0, 0.5, 3.0))
    settings = _two(diagnostics=True, landfast=True, landfast_gate="none", n_fast=1)
    run = Steps(folder, settings, start=FROZEN, dt=600.0).step(conc=0.9)
    assert (run.pair, run["ice_time_in"]) == (FAST, 600.0)
    run.step(conc=0.05)
    assert (run.pair, run["ice_time_in"], run["ice_conc_min"]) == (WATER, 1200.0, 0.9)
    run = Steps(folder, settings, start=FROZEN, dt=600.0).step(conc=0.8, hook=STRANDED)
    assert (run["ice_time_in"], run["ice_conc_min"]) == (0.0, -1.0)


def test_diagnostics_pure_rules(folder):
    """Pure mode: the concentration and the thickness of the step start in the release step only
    (the release at step 0 included, a sample that is not valid left out); the time without the
    steps that ended outside (also stranded) or found no ice node, the step of a threshold end
    included; the thickness at the ice end from the step end, or from the step start after an
    all-masked stage, and none for a loss.

    Mutants: the release sample of every step -> red; the time of a step that ended outside and
    was stranded counted -> red; the thickness at an all-masked end from the step end -> red."""
    settings = _pure(volume_var="m_ice")
    samples = dict(ice_conc0=0.7, ice_conc0_ok=1.0, ice_thick0=1.2, ice_thick0_ok=1.0,
                   ice_thick=1.1, ice_thick_ok=1.0)
    run = Steps(folder, settings, dt=600.0).step(conc=0.6, **samples)
    assert (run["ice_conc_release"], run["ice_thick_release"]) == (0.7, 1.2)
    assert (run["ice_time_in"], run["ice_conc_min"], run["ice_thick_max"]) == (600.0, 0.6, 1.1)
    run.step(conc=0.1, **{**samples, "ice_conc0": 0.6, "ice_thick0": 1.1, "ice_thick": 0.4})
    assert run.pair == MELTED_AWAY
    assert (run["ice_conc_release"], run["ice_thick_release"], run["ice_thick_end"]) == (0.7, 1.2,
                                                                                        0.4)
    assert (run["ice_time_in"], run["ice_conc_min"], run["ice_thick_max"]) == (1200.0, 0.6, 1.1)
    # released in step 2; the start sample is not valid, the thickness is
    run = Steps(folder, settings, dt=600.0, start=UNBORN, release_step=2)
    run.step(begin=UNBORN, **samples).step(begin=UNBORN, **samples)
    assert math.isnan(run["ice_conc_release"]) and run["ice_time_in"] == 0.0
    run.step(begin=WATER, conc=0.6, **{**samples, "ice_conc0_ok": 0.0})
    assert math.isnan(run["ice_conc_release"]) and run["ice_thick_release"] == 1.2
    # all-masked: the end is at the step start
    run = Steps(folder, settings, dt=600.0).step(conc=0.0, am=1.0, **samples)
    assert (run.pair, run["ice_thick_end"], run["ice_time_in"]) == (MELTED_AWAY, 1.2, 0.0)
    # outside: lost, or stranded by the beaching hook
    for hook in (LOST, STRANDED):
        run = Steps(folder, settings, dt=600.0).step(conc=0.9, hook=hook, ice_outside=1.0,
                                                     **samples)
        assert (run.pair, run["ice_time_in"]) == (hook, 0.0)
        assert math.isnan(run["ice_thick_end"]) and run["ice_conc_min"] == -1.0
        assert run["ice_conc_release"] == 0.7


def test_diagnostics_pure_without_thickness(folder):
    """Pure mode without a thickness: the time in ice, the smallest concentration and the
    concentration at release each go to their own property.

    Mutant: two outputs of the kernel swapped -> red."""
    run = Steps(folder, _pure(), dt=600.0).step(conc=0.6, ice_conc0=0.7, ice_conc0_ok=1.0)
    assert (run["ice_time_in"], run["ice_conc_min"], run["ice_conc_release"]) == (600.0, 0.6, 0.7)
    assert "ice_thick_max" not in run.state.extras


def test_diagnostics_pure_invalid_thickness(folder):
    """A thickness that is not valid is not written, whatever the value beside it: at the
    release, at a threshold end (step end) and at an all-masked end (step start).

    Mutant: the validity ignored at the ice end -> red."""
    settings = _pure(volume_var="m_ice")
    start = dict(ice_conc0=0.7, ice_conc0_ok=1.0, ice_thick0=1.2)
    run = Steps(folder, settings, dt=600.0).step(conc=0.1, ice_thick=0.4, ice_thick_ok=0.0,
                                                 ice_thick0_ok=0.0, **start)
    assert run.pair == MELTED_AWAY
    assert math.isnan(run["ice_thick_release"]) and math.isnan(run["ice_thick_end"])
    run = Steps(folder, settings, dt=600.0).step(conc=0.0, am=1.0, ice_thick=0.4,
                                                 ice_thick_ok=1.0, ice_thick0_ok=0.0, **start)
    assert run.pair == MELTED_AWAY
    assert math.isnan(run["ice_thick_release"]) and math.isnan(run["ice_thick_end"])


def test_shape_reaches_the_kernel():
    """``for_run`` picks the kernel of the run's dimension."""
    module = sea_ice.SeaIce.parse_config(_two())
    for vertical, name in (("2d", "sea_ice_two_state_post_2d_counts"),
                           ("z_level", "sea_ice_two_state_post_3d_counts")):
        kernels = {k.hook: k.function.__name__ for k in
                   module.for_run(RunShape(vertical)).kernels()}
        assert kernels["post_step"] == name
