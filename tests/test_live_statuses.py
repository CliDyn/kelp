"""Beaching, expiry and the record velocity of the module statuses.

A SURFACED particle can beach like an ALIVE one (the coastal set: the depth,
coastal-element and stochastic criteria, and the remap of a failed step), and
loses its reason when it does; a SETTLED or RETIRED particle never beaches.
The maximum particle age retires the mobile set (ALIVE and SURFACED, and
BEACHED when stranded particles can be resuspended); SETTLED and RETIRED never
expire.  The record velocity keeps ``u`` and ``v`` where the particle is in
the mobile set before and after the step, and ``w`` only where it is ALIVE
before and after.

The statuses are put in place by the tests: a state built by hand for the
helpers and the direct runs, and ``tests._module_probe.inject_statuses`` for a
configured run.  Each test names in its docstring the faulty implementation
(mutant) that turns it red.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

import kelp.tracking as tracking
from kelp.core.config import BeachingConfig, ModeConfig, NumericsConfig
from kelp.core.io import VelocityField
from kelp.core.mesh import build_boundary_info, find_nearest_nodes
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason, make_state
from kelp.core.release import expire_aged, mask_inactive_velocity
from kelp.engine import registry
from kelp.engine.capabilities import RunFacts
from kelp.numerics.beaching import BeachRunConfig
from tests import _gen_golden_stores as gs
from tests import _stats_synth as synth
from tests._module_probe import Outcomes, inject_statuses, outcomes_resolved

DT = 3600.0
FACTS_3D = RunFacts(backend="numba", mesh="fesom2", vertical="z_level", integrator="rk2",
                    diffusion="off", composition=None, time_dir=1.0)


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with no runtime module; restored after the test."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    return monkeypatch


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _state(mesh, lon, lat, status, *, z=None, reasons=None):
    """A state at ``(lon, lat[, z])`` with the given statuses, fresh anchors
    and the reasons ``reasons`` (None: zeros)."""
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    fr = (np.zeros(st.n_particles, dtype=np.int8) if reasons is None
          else np.asarray([int(r) for r in reasons], dtype=np.int8))
    return st.replace(status=np.asarray([int(s) for s in status], dtype=np.int32),
                      nearest_node=find_nearest_nodes(mesh, st.lon, st.lat),
                      failure_reason=fr)


def _vel(mesh, eta=0.0):
    return VelocityField(u=np.zeros(mesh.n_elements), v=np.zeros(mesh.n_elements),
                         eta=np.full(mesh.n_nodes, float(eta)))


def _hook(state, prev_status, mesh, vel, criteria, *, step_i=0, pid_offset=0, **beach):
    """``_apply_beaching_hook`` with the per-run constants built as the loop
    builds them (``depth_min`` 0.3, the zone ``2 * depth_min``, seed 7)."""
    cfg = BeachingConfig(enabled=True, criteria=list(criteria), depth_min=0.3, **beach)
    crit = frozenset(cfg.criteria)
    need_topo = bool({"coastal_element", "stochastic"} & crit)
    elem_coastal = None
    if need_topo:
        build_boundary_info(mesh)
        elem_coastal = mesh._elem_is_coastal
    zone = cfg.zone_depth if cfg.zone_depth is not None else 2.0 * cfg.depth_min
    run_cfg = BeachRunConfig(cfg=cfg, crit=crit, need_topo=need_topo,
                             elem_coastal=elem_coastal, seed=7, zone=zone,
                             pid_offset=int(pid_offset))
    wet = np.zeros(state.n_particles, dtype=np.int32)
    out, _ = tracking._apply_beaching_hook(state, np.asarray(prev_status), mesh, vel, run_cfg,
                                           wet, 0, step_i, DT)
    return out


def _statuses(out):
    return [int(s) for s in out.status]


def _beach_run(mesh, ds, init, beaching, *, n_steps, path, modules, max_age_steps=None,
               with_vel_u=False):
    """``run_single_realization`` (Euler, discrete, forward, 2-D) on the
    beaching mesh with a trajectory store at ``path``; returns the store's
    ``status`` and ``failure_reason`` as ``(P, T)`` arrays and its status
    attributes, and with ``with_vel_u`` also its ``vel_u`` ``(P, T)``."""
    import xarray as xr
    from kelp.readers import get_reader
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, time_dir=1.0)
    numerics = NumericsConfig(dt=DT, integrator="euler", beaching=beaching)
    kw = {}
    if max_age_steps is not None:
        kw["max_age_steps"] = int(max_age_steps)
    writer = TrajectoryWriter(str(path), init.n_particles)
    writer.open()
    try:
        run_single_realization(mesh, ds, get_reader("fesom2"), init, mode, numerics,
                               start_time_idx=0, n_steps=n_steps,
                               n_time_total=int(ds.sizes["time"]), writer=writer,
                               modules=modules, **kw)
    finally:
        writer.close()
    with xr.open_dataset(path, decode_times=False) as out:
        assert out["status"].dims == ("trajectory", "time")
        got = (out["status"].values.copy(), out["failure_reason"].values.copy(),
               dict(out["status"].attrs))
        if with_vel_u:
            got = got + (out["vel_u"].values.copy(),)
        return got


# ---------------------------------------------------------------------------
# beaching, on states built by hand
# ---------------------------------------------------------------------------

def test_depth_beaches_surfaced():
    """The depth criterion (``use_eta``, a falling ssh) beaches a SURFACED
    particle on a dry node as it beaches an ALIVE one there.

    Mutant: the beaching kernel's mask on ALIVE alone (``beaching.py``, the
    SURFACED particle stays SURFACED): red."""
    mesh = gs._mesh(depth=1.0)
    st = _state(mesh, [2.0, 2.0], [2.0, 2.0], [S.SURFACED, S.ALIVE])
    out = _hook(st, st.status, mesh, _vel(mesh, eta=-0.85), ["depth"], use_eta=True)
    assert _statuses(out) == [S.BEACHED, S.BEACHED]
    wet = _hook(st, st.status, mesh, _vel(mesh, eta=0.0), ["depth"], use_eta=True)
    assert _statuses(wet) == [S.SURFACED, S.ALIVE]


def test_coastal_element_beaches_surfaced():
    """With only the ``coastal_element`` criterion (deep water), a SURFACED
    particle in a rim element is BEACHED; one in an interior element stays
    SURFACED.  This pins the containment subset of the hook on its own: the
    containing element is looked up for the coastal set.

    Mutants: the containment subset on ALIVE alone (``tracking.py``, the
    SURFACED particle keeps element -1 and no coastal contact): red; the
    beaching kernel's mask on ALIVE alone: red."""
    mesh = gs._mesh(depth=5.0)
    st = _state(mesh, [0.2, 0.2, 2.0], [0.2, 0.2, 2.1], [S.SURFACED, S.ALIVE, S.SURFACED])
    out = _hook(st, st.status, mesh, _vel(mesh), ["coastal_element"])
    assert _statuses(out) == [S.BEACHED, S.BEACHED, S.SURFACED]


def test_stochastic_beaches_surfaced():
    """The stochastic criterion beaches a SURFACED particle in the zone
    (``t_beach = 1 s``: p = 1); at p = 0.5 the decision of each SURFACED
    particle is that of its ALIVE twin (the draw keyed by the particle's
    index), in a state of all SURFACED and in a mixed one.

    Mutant: the beaching kernel's mask on ALIVE alone (no draw for SURFACED
    particles): red."""
    mesh = gs._mesh(depth=0.5)                        # 0.5 m < zone 0.6 m
    st = _state(mesh, [2.0, 2.0], [2.1, 2.1], [S.SURFACED, S.ALIVE])
    out = _hook(st, st.status, mesh, _vel(mesh), ["stochastic"], t_beach=1.0)
    assert _statuses(out) == [S.BEACHED, S.BEACHED]

    n = 64
    lon, lat = np.full(n, 2.0), np.full(n, 2.1)
    half = DT / math.log(2.0)
    twin = _state(mesh, lon, lat, [S.ALIVE] * n)
    surf = _state(mesh, lon, lat, [S.SURFACED] * n)
    mixed = _state(mesh, lon, lat, [S.SURFACED, S.ALIVE] * (n // 2))
    kw = dict(t_beach=half, step_i=5, pid_offset=11)
    ref = _hook(twin, twin.status, mesh, _vel(mesh), ["stochastic"], **kw).status == S.BEACHED
    assert 0 < int(ref.sum()) < n
    for st in (surf, mixed):
        got = _hook(st, st.status, mesh, _vel(mesh), ["stochastic"], **kw).status == S.BEACHED
        np.testing.assert_array_equal(got, ref)


def test_on_failure_remaps_surfaced():
    """A particle SURFACED before the step and OUTSIDE after it, in a coastal
    context (a shallow anchor), is remapped to BEACHED with the reason 0, as an
    ALIVE one is.

    Mutant: the newly failed mask on ``prev_status == ALIVE`` (the SURFACED
    particle stays OUTSIDE): red."""
    mesh = gs._mesh(depth=0.5)
    st = _state(mesh, [2.0, 2.0], [2.1, 2.1], [S.OUTSIDE, S.OUTSIDE],
                reasons=[StatusReason.OUT_OF_BOUNDS] * 2)
    prev = np.array([S.SURFACED, S.ALIVE], dtype=np.int32)
    out = _hook(st, prev, mesh, _vel(mesh), ["on_failure"])
    assert _statuses(out) == [S.BEACHED, S.BEACHED]
    assert out.failure_reason.tolist() == [0, 0]


def test_settled_not_coastal():
    """SETTLED and RETIRED particles on a dry node in a rim element stay as
    they are under every criterion (depth, coastal element, stochastic with
    p = 1), with their reasons; the ALIVE control beaches.

    Mutant: SETTLED in the coastal set (it becomes BEACHED): red."""
    mesh = gs._mesh(depth=0.1)
    st = _state(mesh, [0.2, 0.2, 0.2], [0.2, 0.2, 0.2], [S.SETTLED, S.RETIRED, S.ALIVE],
                reasons=[StatusReason.BOTTOM_HIT, StatusReason.SURFACE_HIT, 0])
    out = _hook(st, st.status, mesh, _vel(mesh), ["depth", "coastal_element", "stochastic"],
                t_beach=1.0)
    assert _statuses(out) == [S.SETTLED, S.RETIRED, S.BEACHED]
    assert out.failure_reason.tolist() == [int(StatusReason.BOTTOM_HIT),
                                           int(StatusReason.SURFACE_HIT), 0]


def test_beached_surfaced_reason_cleared():
    """A SURFACED particle that beaches loses its reason (SURFACE_HIT -> 0);
    an ALIVE particle beached in the same step keeps its reason; the input
    state's reasons are not modified.

    Mutants: the clear dropped (the reason stays 3): red; the beaching kernel's
    mask on ALIVE alone (the particle is not beached): red."""
    mesh = gs._mesh(depth=0.1)
    reasons = [StatusReason.SURFACE_HIT, StatusReason.OUT_OF_BOUNDS]
    st = _state(mesh, [2.0, 2.0], [2.0, 2.0], [S.SURFACED, S.ALIVE], reasons=reasons)
    out = _hook(st, st.status, mesh, _vel(mesh), ["depth"])
    assert _statuses(out) == [S.BEACHED, S.BEACHED]
    assert out.failure_reason.tolist() == [0, int(StatusReason.OUT_OF_BOUNDS)]
    assert st.failure_reason.tolist() == [int(r) for r in reasons]


def test_beached_alive_reason_kept():
    """An ALIVE particle with a reason set by hand (OUT_OF_BOUNDS) keeps it
    when it beaches, as in KELP 1.3.1; nothing else is beached, and the hook
    returns the reason array it was given.

    Mutant: the reason cleared for every beached particle (the reason becomes
    0): red."""
    mesh = gs._mesh(depth=0.1)
    st = _state(mesh, [2.0], [2.0], [S.ALIVE], reasons=[StatusReason.OUT_OF_BOUNDS])
    out = _hook(st, st.status, mesh, _vel(mesh), ["depth"])
    assert _statuses(out) == [S.BEACHED]
    assert out.failure_reason.tolist() == [int(StatusReason.OUT_OF_BOUNDS)]
    assert out.failure_reason is st.failure_reason


# ---------------------------------------------------------------------------
# beaching in the loop
# ---------------------------------------------------------------------------

def test_loop_surfaced_beaches(sandbox, tmp_path):
    """A direct run with SURFACED declared, the depth criterion on a falling
    ssh and ``resuspension: auto``: the SURFACED particle (reason SURFACE_HIT)
    is BEACHED with the reason 0 in the record of the step the node dries, as
    its ALIVE twin, and comes back ALIVE (never SURFACED) when the node is wet
    again.

    Mutant: the beaching kernel's mask on ALIVE alone (the SURFACED particle
    never beaches): red."""
    eta = [0.0, 0.0, -0.85, -0.85, 0.0, 0.0, 0.0, 0.0]
    mesh = gs._mesh(depth=1.0)
    ds = gs._ds(mesh, eta)
    init = _state(mesh, [2.0, 2.0], [2.0, 2.0], [S.SURFACED, S.ALIVE],
                  reasons=[StatusReason.SURFACE_HIT, 0])
    beach = BeachingConfig(enabled=True, criteria=["depth"], depth_min=0.3, use_eta=True,
                           resuspension="auto", min_wet_steps=1)
    status, reason, _ = _beach_run(mesh, ds, init, beach, n_steps=7, path=tmp_path / "b.nc",
                                   modules=outcomes_resolved(surface="to_surfaced"))
    k = 2                                   # the first record of a dry node
    assert status[0, :k].tolist() == [S.SURFACED] * k
    assert reason[0, :k].tolist() == [int(StatusReason.SURFACE_HIT)] * k
    assert status[0, k] == S.BEACHED and reason[0, k] == 0
    assert np.all(reason[0, k:] == 0)
    later = status[0, k:]
    assert S.SURFACED not in later.tolist()
    assert set(later.tolist()) == {int(S.BEACHED), int(S.ALIVE)}
    assert later[-1] == S.ALIVE
    np.testing.assert_array_equal(status[0, k:], status[1, k:])


def test_loop_coastal_element_surfaced(sandbox, tmp_path):
    """A direct run with SURFACED declared and only the ``coastal_element``
    criterion (deep water, no flow): the SURFACED particle in a rim element
    is recorded BEACHED with the reason 0 and NaN ``vel_u`` in the record of
    the first step; the one in an interior element stays SURFACED with its
    reason SURFACE_HIT and a finite ``vel_u`` in every record.

    Mutant: the containment subset of the hook on ALIVE alone (the rim
    particle keeps element -1, no coastal contact, stays SURFACED): red."""
    mesh = gs._mesh(depth=5.0)
    ds = gs._ds(mesh, [0.0] * 5)
    hit = int(StatusReason.SURFACE_HIT)
    init = _state(mesh, [2.1, 2.0], [0.15, 2.1], [S.SURFACED, S.SURFACED], reasons=[hit, hit])
    beach = BeachingConfig(enabled=True, criteria=["coastal_element"], depth_min=0.3)
    status, reason, _, vel_u = _beach_run(
        mesh, ds, init, beach, n_steps=4, path=tmp_path / "c.nc",
        modules=outcomes_resolved(surface="to_surfaced"), with_vel_u=True)
    assert status[0, 0] == S.BEACHED and reason[0, 0] == 0
    assert np.all(np.isnan(vel_u[0]))
    assert np.all(status[0] == S.BEACHED)
    assert np.all(status[1] == S.SURFACED)
    assert np.all(reason[1] == hit)
    assert np.all(np.isfinite(vel_u[1]))


def test_loop_on_failure_surfaced(sandbox, tmp_path):
    """A direct run with SURFACED declared and only the ``on_failure``
    criterion: an eastward flow pushes two SURFACED particles out of the
    mesh in the first step.  The one whose anchor sits in shallow water
    (0.5 m, below the zone 0.6 m) is recorded BEACHED with the reason 0, the
    one in deep water OUTSIDE with the reason OUT_OF_BOUNDS; both have NaN
    ``vel_u`` in that record.

    Mutant: the newly failed mask on ``prev_status == ALIVE`` (the shallow
    particle stays OUTSIDE): red."""
    def depth(lon, lat):
        return np.where(np.asarray(lat) < 2.0, 0.5, 5.0)

    mesh = gs._mesh(depth=depth)
    ds = gs._ds(mesh, [0.0] * 4, u=2.0)
    hit = int(StatusReason.SURFACE_HIT)
    init = _state(mesh, [3.95, 3.95], [1.0, 3.0], [S.SURFACED, S.SURFACED], reasons=[hit, hit])
    beach = BeachingConfig(enabled=True, criteria=["on_failure"], depth_min=0.3)
    status, reason, _, vel_u = _beach_run(
        mesh, ds, init, beach, n_steps=3, path=tmp_path / "f.nc",
        modules=outcomes_resolved(surface="to_surfaced"), with_vel_u=True)
    assert status[0, 0] == S.BEACHED and reason[0, 0] == 0
    assert status[1, 0] == S.OUTSIDE
    assert reason[1, 0] == int(StatusReason.OUT_OF_BOUNDS)
    assert np.isnan(vel_u[0, 0]) and np.isnan(vel_u[1, 0])


# ---------------------------------------------------------------------------
# expiry
# ---------------------------------------------------------------------------

_ALL = [S.ALIVE, S.SURFACED, S.SETTLED, S.RETIRED, S.BEACHED, S.OUTSIDE, S.NOT_RELEASED,
        S.EXPIRED]


@pytest.mark.parametrize("released", [False, True], ids=["release_step_none", "release_step"])
@pytest.mark.parametrize("include_beached", [False, True])
def test_expiry_classes(released, include_beached):
    """Both branches of ``expire_aged`` (no release steps, and release steps):
    ALIVE and SURFACED become EXPIRED when due, BEACHED only with
    ``include_beached``; SETTLED, RETIRED, OUTSIDE, NOT_RELEASED stay; a
    particle not yet due stays; the same object comes back when nothing
    expires (before the age, and a state of SETTLED and RETIRED only).

    Mutants: the old eligibility (ALIVE, BEACHED; SURFACED stays): red;
    SETTLED in the eligible set: red."""
    n = len(_ALL)
    st = make_state(np.full(n + 1, 2.0), np.full(n + 1, 2.0))
    st = st.replace(status=np.array([int(s) for s in _ALL] + [int(S.SURFACED)],
                                    dtype=np.int32))
    g = 4
    if released:
        # the last particle (SURFACED) was released at step 3: not due at 4
        st = st.replace(release_step=np.array([0, 1, 0, 2, -1, 0, 0, 0, 3], dtype=np.int64))
    out = expire_aged(st, g, 2, include_beached=include_beached)
    want = [S.EXPIRED, S.EXPIRED, S.SETTLED, S.RETIRED,
            S.EXPIRED if include_beached else S.BEACHED,
            S.OUTSIDE, S.NOT_RELEASED, S.EXPIRED, S.EXPIRED if not released else S.SURFACED]
    assert _statuses(out) == [int(s) for s in want]
    assert st.status[1] == S.SURFACED                       # the input unchanged
    assert out.status.dtype == st.status.dtype

    assert expire_aged(st, 1, 2, include_beached=include_beached) is st
    fixed = st.replace(status=np.array([int(S.SETTLED), int(S.RETIRED)] * 4
                                       + [int(S.SETTLED)], dtype=np.int32))
    assert expire_aged(fixed, g, 2, include_beached=include_beached) is fixed


def test_expiry_clears_surfaced_reason():
    """An expiring SURFACED particle carries the reason NONE, as an expiring
    ALIVE or BEACHED one does (the reason describes the current status); the
    reason array is the input's object when no SURFACED particle expires.

    Mutant: the reason left as it was (SURFACE_HIT on an EXPIRED particle): red."""
    st = make_state(np.full(3, 2.0), np.full(3, 2.0))
    st = st.replace(status=np.array([int(S.SURFACED), int(S.ALIVE), int(S.OUTSIDE)], dtype=np.int32),
                    failure_reason=np.array([int(StatusReason.SURFACE_HIT), 0,
                                             int(StatusReason.OUT_OF_BOUNDS)], dtype=np.int8))
    out = expire_aged(st, 4, 2, include_beached=False)
    assert _statuses(out) == [int(S.EXPIRED), int(S.EXPIRED), int(S.OUTSIDE)]
    assert out.failure_reason.tolist() == [0, 0, int(StatusReason.OUT_OF_BOUNDS)]
    assert out.failure_reason.dtype == np.int8
    assert st.failure_reason[0] == int(StatusReason.SURFACE_HIT)      # the input unchanged
    alive = st.replace(status=np.array([int(S.ALIVE)] * 2 + [int(S.OUTSIDE)], dtype=np.int32))
    assert expire_aged(alive, 4, 2, include_beached=False).failure_reason is alive.failure_reason


def test_loop_expiry_classes(sandbox, tmp_path):
    """A direct run with the module statuses declared, ``max_age_steps = 2``
    and beaching with ``resuspension: auto``: at global step 2 the SURFACED,
    the BEACHED (on a dry node) and the ALIVE particles are EXPIRED; the
    SETTLED and the RETIRED ones keep their statuses to the end.  The store's
    flags hold EXPIRED.

    Mutant: the old eligibility (SURFACED is not retired): red."""
    def depth(lon, lat):
        return np.where(np.asarray(lon) < 0.5, 0.1, 5.0)

    mesh = gs._mesh(depth=depth)
    ds = gs._ds(mesh, [0.0] * 6)
    init = _state(mesh, [2.0, 0.0, 0.0, 2.5, 3.0], [2.0, 2.0, 2.0, 2.0, 2.0],
                  [S.SURFACED, S.BEACHED, S.SETTLED, S.RETIRED, S.ALIVE])
    mods = outcomes_resolved(surface="to_surfaced", bottom="to_settled",
                             proposals=[("retired", "none")], max_age=True)
    beach = BeachingConfig(enabled=True, criteria=["depth"], depth_min=0.3,
                           resuspension="auto", min_wet_steps=1)
    status, _, attrs = _beach_run(mesh, ds, init, beach, n_steps=4, path=tmp_path / "e.nc",
                                  modules=mods, max_age_steps=2)
    before = [S.SURFACED, S.BEACHED, S.SETTLED, S.RETIRED, S.ALIVE]
    after = [S.EXPIRED, S.EXPIRED, S.SETTLED, S.RETIRED, S.EXPIRED]
    for k in (0, 1):
        assert status[:, k].tolist() == [int(s) for s in before], k
    for k in (2, 3):
        assert status[:, k].tolist() == [int(s) for s in after], k
    assert int(S.EXPIRED) in [int(v) for v in np.atleast_1d(attrs["flag_values"])]


# ---------------------------------------------------------------------------
# the record velocity
# ---------------------------------------------------------------------------

#: (status before the step, status after it, u and v kept, w kept)
_TRANSITIONS = [
    (S.ALIVE, S.ALIVE, True, True),
    (S.ALIVE, S.SURFACED, True, False),
    (S.SURFACED, S.SURFACED, True, False),
    (S.SURFACED, S.ALIVE, True, False),
    (S.SURFACED, S.OUTSIDE, False, False),
    (S.SURFACED, S.BEACHED, False, False),
    (S.SETTLED, S.SETTLED, False, False),
    (S.ALIVE, S.RETIRED, False, False),
]


def _vel_state(before, after, *, three_d=True):
    n = len(after)
    st = make_state(np.full(n, 2.0), np.full(n, 2.0), np.zeros(n) if three_d else None)
    base = np.arange(1, n + 1, dtype=np.float64)
    return st.replace(status=np.array([int(s) for s in after], dtype=np.int32),
                      u=0.1 * base, v=-0.2 * base,
                      w=(1e-3 * base) if three_d else None), \
        np.array([int(s) for s in before], dtype=np.int32)


def test_velocity_rule_transitions():
    """``mask_inactive_velocity``: ``u`` and ``v`` are kept where the particle
    is in the mobile set before and after the step, ``w`` only where it is
    ALIVE before and after (the transitions of ``_TRANSITIONS``); each mask
    counts only when its arrays are there, so a 2-D state whose particles are
    only ALIVE and SURFACED comes back as the same object; the inputs are
    never modified, and an array whose mask is not applied is passed on as
    the same array.

    Mutants: one shared mask (``u``, ``v`` NaN for SURFACED): red; ``w`` with
    the mobile set (``w`` kept for SURFACED): red; the ``w`` mask not gated on
    ``w`` being present (the 2-D same-object cases come back as a copy): red."""
    before = [t[0] for t in _TRANSITIONS]
    after = [t[1] for t in _TRANSITIONS]
    st, prev = _vel_state(before, after)
    keep = (st.u.copy(), st.v.copy(), st.w.copy(), st.status.copy(), prev.copy())
    out = mask_inactive_velocity(st, prev)
    for i, (_, _, uv_kept, w_kept) in enumerate(_TRANSITIONS):
        label = f"{S(before[i]).name}->{S(after[i]).name}"
        assert np.isfinite(out.u[i]) == uv_kept, label
        assert np.isfinite(out.v[i]) == uv_kept, label
        assert np.isfinite(out.w[i]) == w_kept, label
        if uv_kept:
            assert out.u[i] == st.u[i] and out.v[i] == st.v[i], label
        if w_kept:
            assert out.w[i] == st.w[i], label
    for a, b in zip((st.u, st.v, st.w, st.status, prev), keep):
        np.testing.assert_array_equal(a, b)

    all_alive, prev_a = _vel_state([S.ALIVE] * 3, [S.ALIVE] * 3)
    assert mask_inactive_velocity(all_alive, prev_a) is all_alive
    # 3-D, ALIVE -> SURFACED only: w masked, u and v passed on as the same arrays
    sw, prev_sw = _vel_state([S.ALIVE, S.ALIVE], [S.ALIVE, S.SURFACED])
    out = mask_inactive_velocity(sw, prev_sw)
    assert out.u is sw.u and out.v is sw.v
    assert np.isnan(out.w[1]) and out.w[0] == sw.w[0]

    for pair in ([(S.SURFACED, S.SURFACED), (S.ALIVE, S.ALIVE)],
                 [(S.ALIVE, S.SURFACED)],
                 [(S.SURFACED, S.ALIVE), (S.ALIVE, S.SURFACED)]):
        st2, prev2 = _vel_state([p[0] for p in pair], [p[1] for p in pair], three_d=False)
        assert st2.w is None
        assert mask_inactive_velocity(st2, prev2) is st2, pair
    st2, prev2 = _vel_state([S.SURFACED, S.ALIVE], [S.OUTSIDE, S.ALIVE], three_d=False)
    out = mask_inactive_velocity(st2, prev2)
    assert out.w is None
    assert np.isnan(out.u[0]) and np.isnan(out.v[0])
    assert out.u[1] == st2.u[1] and out.v[1] == st2.v[1]


def _numerics_3d():
    from tests._gen_golden_3d import RUN_DT
    return NumericsConfig(dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
                          w_interp="barycentric", temporal_interp=True)


def test_loop_surfaced_velocity(sandbox):
    """A direct 3-D run (a uniform sinking ``w``) with SURFACED declared: every
    record of the SURFACED particle has finite ``vel_u`` and ``vel_v`` and NaN
    ``vel_w``; its ALIVE neighbour's velocities are finite everywhere.

    Mutant: one shared mask (``vel_u``, ``vel_v`` NaN for the SURFACED
    particle): red."""
    from tests._gen_golden_3d import _init_state
    case = synth.case_3d(n_time=8)
    ds = case.ds.copy(deep=True)
    ds["w"][:] = -2e-3
    case = dataclasses.replace(case, ds=ds)
    init = _init_state(case.mesh, [4.8, 4.8], [5.0, 5.0], [0.0, 0.0])
    init = init.replace(status=np.array([S.SURFACED, S.ALIVE], dtype=np.int32),
                        failure_reason=np.zeros(2, dtype=np.int8))
    rec = synth.run(case, init, _numerics_3d(), n_steps=6,
                    modules=outcomes_resolved(surface="to_surfaced",
                                              facts=FACTS_3D))["record"].to_arrays()
    assert np.all(rec["status"][:, 0] == S.SURFACED)
    assert np.all(np.isfinite(rec["vel_u"][:, 0])) and np.all(np.isfinite(rec["vel_v"][:, 0]))
    assert np.all(np.isnan(rec["vel_w"][:, 0]))
    for name in ("vel_u", "vel_v", "vel_w"):
        assert np.all(np.isfinite(rec[name][:, 1])), name
    assert rec["z"][-1, 1] > 0.0                         # the ALIVE one sinks


def test_switch_step_record(sandbox, tmp_path):
    """A configured 3-D run (``run_tracking``) with the module ``outcomes``
    (``surface: to_surfaced``), ``mode.track_failure_reason: true`` and the
    test injector rule "lon >= 4.63": the record of the step in which a
    particle becomes SURFACED has finite ``vel_u`` and ``vel_v`` and NaN
    ``vel_w`` (the record before it a finite ``vel_w``), and so has every
    later record of that particle; a particle that never crosses keeps finite
    velocities.

    Mutant: one shared mask (the switch record's ``vel_u`` NaN): red."""
    import xarray as xr
    from kelp.core.config import load_config
    registry.register_module(Outcomes)
    lim = 4.63
    inject_statuses(sandbox, ("surfaced", lambda lon, lat, z: lon >= lim))
    n_time = 12
    mesh_path, data = gs._zlevel_files(tmp_path, depth=gs._deep, eta=np.zeros(n_time),
                                       n_time=n_time)
    cfg_path = gs._yaml3d(
        tmp_path, mesh={"type": "fesom2", "meshpath": str(mesh_path)}, data=data,
        seeds=[(4.60, 5.0, 10.0), (4.61, 4.8, 20.0), (4.62, 5.2, 5.0), (4.3, 5.0, 10.0)],
        mode={**gs._ZMODE, "track_failure_reason": True},
        numerics={**gs._ZNUM, "integrator": "rk2"},
        time_={"start_time_idx": 0, "n_steps": 10},
        modules={"outcomes": {"surface": "to_surfaced"}}, output="out.nc")
    tracking.run_tracking(load_config(str(cfg_path)))
    with xr.open_dataset(tmp_path / "out.nc", decode_times=False) as ds:
        status = ds["status"].values
        vu, vv, vw = (ds[k].values for k in ("vel_u", "vel_v", "vel_w"))
    switched = 0
    for p in range(status.shape[0]):
        surf = np.flatnonzero(status[p] == S.SURFACED)
        if surf.size == 0:
            assert np.all(status[p] == S.ALIVE), p
            assert np.all(np.isfinite(vu[p])) and np.all(np.isfinite(vw[p])), p
            continue
        k = int(surf[0])
        assert k >= 1 and np.all(status[p, k:] == S.SURFACED), p
        switched += 1
        assert np.isfinite(vw[p, k - 1]), p
        assert np.all(np.isfinite(vu[p, k:])) and np.all(np.isfinite(vv[p, k:])), p
        assert np.all(np.isnan(vw[p, k:])), p
    assert switched >= 1
    assert np.all(status[3] == S.ALIVE)
