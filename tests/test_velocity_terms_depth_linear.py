"""Velocity terms and the velocity lock with ``u``, ``v`` linear in depth.

A step with ``terms=`` (wind, waves, oil, ice, icebergs) on a field with ``uv_vertical``
``"level"`` or ``"layer_linear"`` runs the unfused step functions, which read the current at the
depth of every stage and hand each stage to the terms.  On z-levels this holds for the two
families that have a fused kernel without terms (``euler_3d_dl``, ``rk2_3d_bary_tinterp_dl``);
sigma layers and velocities on the cell sides have one path with and without terms.

The current of the tests is the same in every column and bent at its data points
(``np.interp`` between them, the outer values held beyond), so a position after a step is a sum
over stages written out in plain Python (``_hand_all`` of
``tests/test_integrators_depth_linear.py``, ``_hand`` of
``tests/test_integrators_depth_linear_sigma.py``).  Only synthetic data.  Each docstring names
changes of the source that turn the test red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kelp.backends.numba.rk_driver import generic_step
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.particles import ParticleStatus, make_state
from kelp.engine.velocity_terms import VelocityTerms
from kelp.numerics import integrators as I
from kelp.numerics.ice_drift import IceStreamRecords, LockTerms
from tests import _terrain_case as terrain
from tests import test_integrators_depth_linear_elements as elements
from tests import test_integrators_depth_linear_sigma as sigma
from tests._bitwise import assert_bitwise
from tests.test_integrators_depth_linear import _assert_step, _deep_mesh, _hand_all
from tests.test_interp_depth_linear import LEVELS, P_PTS

STEP = {"euler": I.euler_step, "rk2": I.rk2_step, "rk4": I.rk4_step}
C = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}
FIELDS = ("lon", "lat", "z", "status", "nearest_node", "u", "v", "w", "failure_reason")
needs_numba = pytest.mark.skipif(not I.HAS_NUMBA, reason="compares with the fused kernels")

DT, GAP = 1800.0, 3600.0        # the step, the time between two records (s)
W0 = 0.008                      # sinking of the water (m/s): 7.2 m in half a step
DU, DV = 0.07, -0.03            # the added velocity (m/s)
ICE = 0.3                       # the ice velocity (m/s)
FORWARD_BACKWARD = pytest.mark.parametrize("td", [1.0, -1.0])


# ---------------------------------------------------------------------------
# terms
# ---------------------------------------------------------------------------

class _Add:
    """An add driver: ``time_dir * (du + shear * z, dv)`` for every particle of the stage."""

    def __init__(self, du=0.0, dv=0.0, shear=0.0):
        self.du, self.dv, self.shear = du, dv, shear

    def __call__(self, mask, *, z, time_dir, **_):
        n = mask.size
        du = self.du + self.shear * z if self.shear else np.full(n, self.du)
        return (time_dir * du, np.full(n, time_dir * self.dv),
                np.zeros(n, dtype=np.uint8))


def _terms(integrator, *add, **kw):
    return VelocityTerms(adds=(_Add(*add),), c=C[integrator], **kw)


def _lock(mesh, alpha, td, u=None):
    """The lock ``alpha`` in ice that moves east everywhere (``u``: its speeds on the cell
    sides)."""
    if u is None:
        u, v, conc = np.full(mesh.n_nodes, ICE), np.zeros(mesh.n_nodes), np.full(mesh.n_nodes, 0.9)
    else:
        v, conc = np.empty(0), np.full(mesh.n_elements, 0.9)
    ice = IceStreamRecords(times=np.array([-1e5, 1e5]), u=np.stack([u, u]), v=np.stack([v, v]),
                           conc=np.stack([conc, conc]), thick=None, thick_is_volume=False,
                           scale=1.0, floor=0.15, band=1e-6)
    return LockTerms(alpha=np.asarray(alpha, dtype=float), kh_scale=None, records=ice,
                     all_masked=np.zeros(len(alpha), dtype=np.uint8), time_dir=td)


# ---------------------------------------------------------------------------
# z-levels: a current that is the same in every column
# ---------------------------------------------------------------------------

def _case(layout, placement):
    """The mesh, the depths of the data points, two records of columns ``(u, v)``, the field of a
    record, the interpolator and three particles off the data points."""
    if layout == "node":
        mesh, points, n = _deep_mesh(), np.asarray(P_PTS[placement]), 9
        start = dict(lon=[4.6, 5.2, 5.4], lat=[4.7, 5.3, 4.8], z=[12.5, 17.5, 26.0])
        interp, levels = "barycentric", len(LEVELS)
    else:
        mesh, points, n = elements._mesh(), np.asarray(elements.P), elements.N_ELEM
        start = dict(lon=elements.LON0, lat=elements.LAT0, z=elements.Z0)
        interp, levels = "leastsq", elements.K
    rng = np.random.default_rng(4)
    columns = [(rng.uniform(0.1, 0.6, points.size), rng.uniform(-0.4, 0.4, points.size))
               for _ in range(2)]

    def field(column):
        u, v = (np.repeat(a[:, None], n, axis=1) for a in column)
        return VelocityField(u=u, v=v, eta=np.zeros(mesh.n_nodes),
                             w=np.full((levels, mesh.n_nodes), W0), uv_layout=layout,
                             uv_vertical=placement)
    state = make_state(*(np.array(start[k], dtype=float) for k in ("lon", "lat", "z")))
    return SimpleNamespace(mesh=mesh, points=points, columns=columns, field=field, state=state,
                           interp=interp)


#: the two families with a fused kernel without terms, and the layouts of the unfused ones
Z_CASES = [("node", "level", "rk2"), ("node", "layer_linear", "rk2"),
           ("element", "layer_linear", "euler"), ("node", "level", "euler"),
           ("element", "layer_linear", "rk2"), ("node", "level", "rk4"),
           ("element", "layer_linear", "rk4")]


def _current(case, integrator, shear=0.0):
    """By hand: the current of stage ``k`` at the depth ``z``, linear between the points and in
    time, plus the term."""
    def uv(k, _x, _y, z):
        part = C[integrator][k] * DT / GAP
        u, v = (np.interp(z, case.points, (1.0 - part) * a + part * b)
                for a, b in zip(*case.columns))
        return u + DU + shear * z, v + DV
    return uv


def _march(case, integrator, td, terms):
    a, b = (case.field(c) for c in case.columns)
    w_interp = "nearest"
    return STEP[integrator](case.state, a, case.mesh, DT, td, uv_interp=case.interp,
                            w_interp=w_interp, vel_next=b, dt_to_next=GAP, terms=terms)


@FORWARD_BACKWARD
def test_a_constant_term_on_z_levels(td):
    """Every particle moves by the current at the depth of each stage, linear between the data
    points, plus the term; its depth changes by ``w`` alone, up to the surface.
    Mutants: the two depth-linear families refused; the layer of the entry depth read; the term
    added at the first stage only."""
    for layout, placement, integrator in Z_CASES:
        case = _case(layout, placement)
        out = _march(case, integrator, td, _terms(integrator, DU, DV))
        dlon, dlat, u, v = _hand_all(integrator, case.state, DT, td, W0,
                                     _current(case, integrator))
        _assert_step(out, case.state, dlon, dlat)
        np.testing.assert_allclose(out.u, u, rtol=1e-12)
        np.testing.assert_allclose(out.v, v, rtol=1e-12)
        np.testing.assert_allclose(out.z, np.maximum(case.state.z + td * W0 * DT, 0.0),
                                   rtol=1e-12)
        assert (out.status == ParticleStatus.ALIVE).all()


@FORWARD_BACKWARD
def test_a_term_reads_the_depth_of_its_stage(td):
    """A term that grows with depth is evaluated at the depth of the stage, as the current is.
    Mutant: the depth at the start of the step handed to every stage of the terms."""
    shear = 2e-3
    for layout, placement, integrator in Z_CASES:
        case = _case(layout, placement)
        out = _march(case, integrator, td, _terms(integrator, DU, DV, shear))
        dlon, dlat, _u, _v = _hand_all(integrator, case.state, DT, td, W0,
                                       _current(case, integrator, shear))
        _assert_step(out, case.state, dlon, dlat)


@FORWARD_BACKWARD
def test_a_locked_particle_keeps_its_depth(td):
    """``alpha = 1``: the ice velocity, no term, no vertical motion, though the water sinks;
    ``alpha = 0`` beside it: the bits of the step without a lock.
    Mutants: ``w_hold`` not passed; the lock left out of the unfused step."""
    alpha = np.array([1.0, 0.0, 1.0])
    held = alpha == 1.0
    for layout, placement, integrator in Z_CASES:
        case = _case(layout, placement)
        lock = _lock(case.mesh, alpha, td)
        out = _march(case, integrator, td, _terms(integrator, DU, DV, lock=lock))
        free = _march(case, integrator, td, _terms(integrator, DU, DV))
        assert_bitwise(out.z[held], case.state.z[held], "z")
        assert not out.w[held].any()
        np.testing.assert_allclose(out.u[held], td * ICE, rtol=1e-14)
        dlon, dlat, *_ = _hand_all(integrator, case.state, DT, td, 0.0, lambda *_: (ICE, 0.0))
        np.testing.assert_allclose((out.lon - case.state.lon)[held], dlon[held], rtol=1e-12,
                                   atol=4e-14)
        np.testing.assert_allclose((out.lat - case.state.lat)[held], dlat[held], atol=2e-15)
        for name in FIELDS:
            if getattr(out, name) is not None:
                assert_bitwise(getattr(out, name)[~held], getattr(free, name)[~held], name)
        assert abs(out.z[1] - case.state.z[1]) > 10.0 and not lock.all_masked.any()


# ---------------------------------------------------------------------------
# a zero term, and the families
# ---------------------------------------------------------------------------

def _parity(integrator, mode):
    """A field with other speeds in every column, walls at depth, particles outside the mesh and
    below the bed: ``(mesh, state, vel, keywords)`` of the cases of the fused kernels' own tests."""
    if integrator == "euler":
        mesh = elements._parity_mesh("mixed")
        a, b = (elements._parity_field(mesh, seed) for seed in (71, 72))
        state, kw = elements._parity_state(mesh, "mixed"), dict(uv_interp="leastsq")
    else:
        fused = pytest.importorskip("tests.test_fused_3d_depth_linear")
        mesh = fused._healpix_mesh()
        a, b = (fused._dl_field(mesh, "level", seed) for seed in (1, 2))
        state, kw = fused._seeds(mesh), dict(uv_interp="barycentric")
    vel = a if mode == "record" else LazyLerpField(a, b, 0.35)
    return mesh, state, vel, dict(kw, w_interp="nearest", vel_next=b, dt_to_next=7200.0)


def _same_bits(got, want):
    for name in FIELDS:
        assert_bitwise(getattr(got, name), getattr(want, name), name)


@pytest.mark.parametrize("integrator", ["euler", "rk2"])
def test_a_zero_term_is_the_unfused_step(integrator):
    """Bit for bit the unfused function without a hook, from a record and between two, forward and
    backward.  Mutant: a keyword (``w_interp``, ``vel_next``) not passed on."""
    unfused = {"euler": I._euler_step_unfused, "rk2": I._rk2_step_unfused}[integrator]
    for mode in ("record", "between"):
        for td in (1.0, -1.0):
            mesh, state, vel, kw = _parity(integrator, mode)
            got = STEP[integrator](state, vel, mesh, 3600.0, td, terms=_terms(integrator), **kw)
            _same_bits(got, unfused(state, vel, mesh, 3600.0, td, 0, True, **kw))
            assert (got.lon != state.lon).any()
            assert (got.failure_reason != 0).any() == (integrator == "euler")


@needs_numba
@pytest.mark.parametrize("integrator", ["euler", "rk2"])
def test_a_zero_term_is_the_fused_step(integrator):
    """The step without terms, which the compiled depth-linear kernel makes: also bit for bit.
    Mutant: a layer read in place of the line in the unfused step."""
    for mode in ("record", "between"):
        for td in (1.0, -1.0):
            mesh, state, vel, kw = _parity(integrator, mode)
            got = STEP[integrator](state, vel, mesh, 3600.0, td, terms=_terms(integrator), **kw)
            _same_bits(got, STEP[integrator](state, vel, mesh, 3600.0, td, **kw))


@needs_numba
@pytest.mark.parametrize("integrator, kernel", [("euler", "_fused_euler_step_3d_dl"),
                                                ("rk2", "_fused_rk2_step_3d_bary_tinterp_dl")])
def test_the_family_of_a_step(monkeypatch, integrator, kernel):
    """Without terms the compiled depth-linear kernel runs; with terms it does not, and the run's
    log of families gets the name of the step that ran.  ``generic_step`` takes the name that
    ``_fused_choice`` gives, too.
    Mutants: ``_fused_choice`` without the depth-linear names; ``on_family`` told the name before
    the change to ``unfused``."""
    calls, told = [], []
    real = getattr(I, kernel)
    monkeypatch.setattr(I, kernel, lambda *a: calls.append(kernel) or real(*a))
    mesh, state, vel, kw = _parity(integrator, "between")
    STEP[integrator](state, vel, mesh, 3600.0, 1.0, **kw)
    assert calls == [kernel]
    got = STEP[integrator](state, vel, mesh, 3600.0, 1.0,
                           terms=_terms(integrator, on_family=told.append), **kw)
    assert calls == [kernel] and told == ["unfused"]
    family = I._fused_choice(state, vel, kw["vel_next"], mesh, integrator, **{
        k: v for k, v in kw.items() if k != "vel_next"})
    assert family in I.UNFUSED_WITH_TERMS
    _same_bits(generic_step(family, state, vel, mesh, 3600.0, 1.0, 0, _terms(integrator), **kw),
               got)


def test_pchip_stays_refused():
    """The reconstruction in time with four records has no step with terms, also linear in depth."""
    case = _case("node", "level")
    a, b = (case.field(c) for c in case.columns)
    recon = ([a, b, a, b], [0.0, GAP, 2 * GAP, 3 * GAP], GAP, 1.0)
    with pytest.raises(ValueError, match="'pchip_rk2_3d_bary_dl' has no twin"):
        I.rk2_step(case.state, b, case.mesh, DT, 1.0, uv_interp="barycentric", w_interp="nearest",
                   recon=recon, terms=_terms("rk2", DU))


# ---------------------------------------------------------------------------
# sigma layers
# ---------------------------------------------------------------------------

@FORWARD_BACKWARD
def test_a_constant_term_on_sigma_layers(tmp_path, td):
    """The current at the stage's fraction of its own column plus the term, over a sloping bed.
    Mutants: the fraction of the start read at every stage; the hook left out of a stage."""
    geo, rule = sigma.Geo(), sigma.Rule()
    mesh, records = sigma._fesomc(tmp_path, geo=geo)
    centres = sigma._centres(sigma.SIG_S)

    def current(_k, s):
        u, v = rule.at(centres, s, 0.0)
        return u + DU, v + DV
    for layout, interp in sigma.CASES:
        vel, state = sigma._as(records[0], layout), sigma._state(geo)
        for integrator in STEP:
            out = STEP[integrator](state, vel, mesh, sigma.DT, td, uv_interp=interp,
                                   w_interp="barycentric", terms=_terms(integrator, DU, DV))
            sigma._assert_hand(out, state, sigma._hand(integrator, state, geo=geo, td=td,
                                                       read_uv=current))


def test_a_lock_and_a_zero_term_on_sigma_layers(tmp_path):
    """A zero term gives the bits of the step without terms; a locked particle moves with the ice
    and stays at its depth over a flat bed.  Mutant: ``w_hold`` not passed."""
    geo = sigma.Geo(gx=0.0, gy=0.0)
    mesh, records = sigma._fesomc(tmp_path, geo=geo)
    vel, state = sigma._as(records[0], "element"), sigma._state(geo)
    kw = dict(uv_interp="leastsq", w_interp="barycentric")
    for integrator in STEP:
        want = STEP[integrator](state, vel, mesh, sigma.DT, 1.0, **kw)
        got = STEP[integrator](state, vel, mesh, sigma.DT, 1.0, terms=_terms(integrator), **kw)
        for name in FIELDS[:-1]:
            assert_bitwise(getattr(got, name), getattr(want, name), name)
        lock = _lock(mesh, [1.0, 0.0, 1.0], 1.0)
        out = STEP[integrator](state, vel, mesh, sigma.DT, 1.0,
                               terms=_terms(integrator, DU, DV, lock=lock), **kw)
        np.testing.assert_allclose(out.z[[0, 2]], state.z[[0, 2]], rtol=1e-14)
        np.testing.assert_allclose(out.u[[0, 2]], ICE, rtol=1e-14)
        assert out.z[1] - state.z[1] > 0.5


# ---------------------------------------------------------------------------
# velocities on the cell sides
# ---------------------------------------------------------------------------

def _channel():
    """Five layers of 10 m in a closed box of 24 x 12 cells, a current along it that is bent at
    the centres of the layers, water that sinks by ``W0``."""
    grid = terrain.grid(np.full((12, 24), 50.0), hc=1e12)
    mesh, ids = terrain.mesh_of(grid)
    speeds = np.array([0.5, 0.1, 0.4, 0.2, 0.6])
    u = np.broadcast_to(speeds[:, None, None], grid.h_u.shape)
    vel = VelocityField(u=terrain.on_sides(u, 0.0 * u, ids), v=np.empty(0),
                        eta=np.zeros(mesh.n_nodes), w=np.full((6, mesh.n_elements), W0),
                        uv_layout="side", uv_vertical="layer_linear")
    middle = terrain.D * 12.3
    state = make_state(np.full(3, middle), np.array([-0.012, 0.004, 0.013]),
                       np.array([17.0, 21.0, 28.0]))
    ice = terrain.on_sides(np.full(u.shape, ICE), 0.0 * u, ids)[0]
    return mesh, vel, state, lambda z: np.interp(z, [5.0, 15.0, 25.0, 35.0, 45.0], speeds), ice


@FORWARD_BACKWARD
def test_a_constant_term_on_cell_sides(td):
    """The current between the centres of the layers at the depth of every stage, plus the term.
    Mutants: the speeds constant in a layer where a hook is given; the hook left out of a stage."""
    mesh, vel, state, line, _ice = _channel()
    for integrator in STEP:
        out = STEP[integrator](state, vel, mesh, DT, td, uv_interp="side",
                               terms=_terms(integrator, DU, DV))
        dlon, dlat, u, v = _hand_all(integrator, state, DT, td, W0,
                                     lambda _k, _x, _y, z: (line(z) + DU, DV))
        np.testing.assert_allclose(out.lon - state.lon, dlon, rtol=1e-6)
        np.testing.assert_allclose(out.lat - state.lat, dlat, rtol=1e-6)
        np.testing.assert_allclose(out.u, u, rtol=1e-6)
        np.testing.assert_allclose(out.z, state.z + td * W0 * DT, rtol=1e-6)


def test_a_zero_term_on_cell_sides():
    """Bit for bit the step without terms."""
    mesh, vel, state, _line, _ice = _channel()
    for integrator in STEP:
        for td in (1.0, -1.0):
            got = STEP[integrator](state, vel, mesh, DT, td, uv_interp="side",
                                   terms=_terms(integrator))
            want = STEP[integrator](state, vel, mesh, DT, td, uv_interp="side")
            for name in ("lon", "lat", "z", "status", "nearest_node", "u", "v", "w"):
                assert_bitwise(getattr(got, name), getattr(want, name), name)


@FORWARD_BACKWARD
def test_a_locked_particle_on_cell_sides(td):
    """The ice velocity and no vertical motion; the free particle beside it has the bits of the
    step without a lock.  Mutant: ``w_hold`` not passed."""
    mesh, vel, state, _line, ice = _channel()
    for integrator in STEP:
        lock = _lock(mesh, [1.0, 0.0, 1.0], td, ice)
        out, free = (STEP[integrator](state, vel, mesh, DT, td, uv_interp="side",
                                      terms=_terms(integrator, DU, DV, lock=way))
                     for way in (lock, None))
        assert_bitwise(out.z[[0, 2]], state.z[[0, 2]], "z")
        np.testing.assert_allclose(out.u[[0, 2]], td * ICE, rtol=1e-6)
        for name in ("lon", "lat", "z", "u", "v", "w"):
            assert_bitwise(getattr(out, name)[1:2], getattr(free, name)[1:2], name)
        assert abs(out.z[1] - state.z[1]) > 10.0
