"""A step with ``bed=`` hands over the depth it came to and the element where it ended.

``euler_step``, ``rk2_step`` and ``rk4_step`` clamp the depth to the bed of the nearest node.
Given an object ``bed`` they leave this clamp out, write the element of every particle that
made its step into ``bed.room(P)`` and call ``bed.keep(before, after)`` between the flow and
the random kicks.  Here a recorder stands for ``bed``.

The mesh is a stair: the beds of the elements lie 20, 40, 60, 80 m deep from west to east, a
node ends with its deepest element.  The water sinks everywhere with the same speed, so the
depth after a step is known without the code under test.  Every family of step runs: the six
compiled 3-D kernels, the unfused functions with and without the edge walk, and the generic
driver with a term that is zero.  Each docstring names changes of the source that turn the
test red.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pytest

from kelp.backends.numba import rk_driver
from kelp.core.io import VelocityField
from kelp.core.mesh import find_containing_elements, find_nearest_nodes, set_grid_hash_cell
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.engine.velocity_terms import VelocityTerms
from kelp.numerics import integrators as I
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.numerics.ice_drift import IceStreamRecords, LockTerms
from kelp.numerics.vertical import clamp_depth
from tests._bitwise import assert_bitwise
from tests.test_integrators_diffusion import _build_grid_mesh

pytestmark = pytest.mark.skipif(not I.HAS_NUMBA, reason="compares with the fused kernels")

LEVELS = np.array([0.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0])
K = LEVELS.size
DT = 3600.0
W0 = 4e-3                       # sinking of the water (m/s): 14.4 m in a step
FIELDS = ("lon", "lat", "z", "status", "nearest_node", "u", "v", "w", "failure_reason", "elem")
STEP = {"euler": I.euler_step, "rk2": I.rk2_step, "rk4": I.rk4_step}
UNFUSED = {"euler": I._euler_step_unfused, "rk2": I._rk2_step_unfused,
           "rk4": I._rk4_step_unfused}
C = {"euler": (0.0,), "rk2": (0.0, 0.5), "rk4": (0.0, 0.5, 0.5, 1.0)}

#: name -> (integrator, layout and placement of u and v, records, walk, terms, what must run)
FAMILIES = {
    "euler_3d": ("euler", "element", "layer", "pair", False, False,
                 (I, "_fused_euler_step_3d")),
    "euler_3d_dl": ("euler", "element", "layer_linear", "pair", False, False,
                    (I, "_fused_euler_step_3d_dl")),
    "rk2_3d": ("rk2", "node", "layer", "pair", False, False,
               (I, "_fused_rk2_step_3d_bary_tinterp")),
    "rk2_3d_dl": ("rk2", "node", "layer_linear", "pair", False, False,
                  (I, "_fused_rk2_step_3d_bary_tinterp_dl")),
    "rk2_3d_pchip": ("rk2", "node", "layer", "pchip", False, False,
                     (I, "_fused_rk2_step_3d_bary_pchip")),
    "rk2_3d_pchip_dl": ("rk2", "node", "layer_linear", "pchip", False, False,
                        (I, "_fused_rk2_step_3d_bary_pchip_dl")),
    "euler_unfused": ("euler", "node", "layer", "pair", False, False, (I, "_euler_step_unfused")),
    "rk2_unfused": ("rk2", "element", "layer", "pair", False, False, (I, "_rk2_step_unfused")),
    "rk4_unfused": ("rk4", "node", "layer", "pair", False, False, (I, "_rk4_step_unfused")),
    "euler_walk": ("euler", "node", "layer", "pair", True, False, (I, "_euler_step_unfused")),
    "rk2_walk": ("rk2", "node", "layer", "pair", True, False, (I, "_rk2_step_unfused")),
    "rk4_walk": ("rk4", "element", "layer_linear", "pair", True, False,
                 (I, "_rk4_step_unfused")),
    "euler_driver": ("euler", "element", "layer", "pair", False, True, (rk_driver, "_final")),
    "rk2_driver": ("rk2", "node", "layer", "pair", False, True, (rk_driver, "_final")),
    "euler_driver_unfused": ("euler", "element", "layer_linear", "pair", False, True,
                             (I, "_euler_step_unfused")),
    "rk4_driver_unfused": ("rk4", "node", "layer", "pair", False, True,
                           (I, "_rk4_step_unfused")),
}
RK2_FUSED = ("rk2_3d", "rk2_3d_dl", "rk2_3d_pchip", "rk2_3d_pchip_dl", "rk2_driver")
every_family = pytest.mark.parametrize("name", list(FAMILIES))


class _Recorder:
    """Stands for ``bed``: keeps what the step hands over and changes nothing."""

    def __init__(self):
        self.elem, self.seen = None, []

    def room(self, n):
        self.elem = np.full(n, -1, dtype=np.int32)
        return self.elem

    def keep(self, before, after):
        self.seen.append((before, after))
        return after


class _Zero:
    """An add driver whose velocity is zero."""

    def __call__(self, mask, **_):
        return np.zeros(mask.size), np.zeros(mask.size), np.zeros(mask.size, dtype=np.uint8)


@lru_cache(maxsize=None)
def _stair(cell=None):
    """The stair, 21 x 21 nodes over 2 x 2 degrees; ``cell``: that of the search for the nearest
    node (much below the distance of the nodes: most searches find an empty window)."""
    axis = np.linspace(4.0, 6.0, 21)
    mesh = _build_grid_mesh(axis, axis)
    bed = 20.0 * np.clip(1.0 + np.floor((mesh.elem_center_lon - 4.0) / 0.5), 1.0, 4.0)
    depth = np.zeros(mesh.n_nodes)
    np.maximum.at(depth, mesh.elem_nodes, bed[:, None])
    mesh.depth, mesh.sigma = depth, LEVELS.copy()
    mesh.metadata = {"elem_bed": bed,
                     "uv_data_last_elem": (np.searchsorted(LEVELS, bed) - 1).astype(np.int32)}
    if cell is not None:
        set_grid_hash_cell(mesh, cell)
    return mesh


def _field(mesh, layout, placement, seed, w0=W0):
    """Another current in every column (up to 0.7 m/s), the same sinking everywhere."""
    rng = np.random.default_rng(seed)
    n = mesh.n_nodes if layout == "node" else mesh.n_elements
    u, v = 0.7 * rng.uniform(-1.0, 1.0, (2, K - 1, n))
    return VelocityField(u=u, v=v, eta=np.zeros(mesh.n_nodes),
                         w=np.full((K, mesh.n_nodes), w0), uv_layout=layout,
                         uv_vertical=placement)


def _state(mesh, walk=False, n=4000):
    """Particles above the bed of their element, most of them within 14 m of it; the first forty
    outside the mesh, forty more on its rim, some that are not alive."""
    rng = np.random.default_rng(8)
    lon, lat = rng.uniform(4.002, 5.998, (2, n))
    lon[:40] = 6.3
    lon[40:80] = 5.9999
    nearest = find_nearest_nodes(mesh, lon, lat)
    elem, inside = find_containing_elements(mesh, lon, lat, nearest)
    assert inside[40:].all() and not inside[:40].any()
    z = np.where(inside, mesh.metadata["elem_bed"][elem] - rng.uniform(0.0, 18.0, n), 15.0)
    state = make_state(lon, lat, z)
    status = state.status.copy()
    status[100::50] = ParticleStatus.BEACHED
    status[101::50] = ParticleStatus.NOT_RELEASED
    return state.replace(status=status, nearest_node=nearest,
                         failure_reason=np.zeros(n, dtype=np.int8),
                         elem=elem.astype(np.int32) if walk else None)


def _terms(integrator, lock=None):
    return VelocityTerms(adds=(_Zero(),), c=C[integrator], lock=lock)


def _arguments(mesh, name, w0=W0):
    """The field, the keywords of the step function and those of the unfused function."""
    integrator, layout, placement, records, _walk, terms, _runs = FAMILIES[name]
    fields = [_field(mesh, layout, placement, seed, w0) for seed in (1, 2, 3, 4)]
    kw = dict(w_interp="nearest", uv_interp="barycentric" if layout == "node" else "leastsq")
    if records == "pchip":
        kw["recon"] = (fields, [0.0, 7200.0, 14400.0, 21600.0], 9000.0, 1.0)
    else:
        kw.update(vel_next=fields[2], dt_to_next=7200.0)
    return fields[1], dict(kw, terms=_terms(integrator)) if terms else kw, kw


def _run(name, mesh, state, bed=None, **more):
    vel, kw, _plain = _arguments(mesh, name)
    if bed is not None:
        more["bed"] = bed
    return STEP[FAMILIES[name][0]](state, vel, mesh, DT, 1.0, **kw, **more)


def _spy(monkeypatch, where, name):
    calls, real = [], getattr(where, name)
    monkeypatch.setattr(where, name, lambda *a, **k: calls.append(name) or real(*a, **k))
    return calls


def _same(got, want, but=()):
    for field in FIELDS:
        if field not in but:
            a, b = getattr(got, field), getattr(want, field)
            assert (a is None) == (b is None), field
            if a is not None:
                assert_bitwise(a, b, field)


def _alive(state):
    return state.status == ParticleStatus.ALIVE


def _check_elements(mesh, elem, after):
    """The element of the search at the end position where the step was made, else -1."""
    made = _alive(after)
    found, inside = find_containing_elements(mesh, after.lon, after.lat, after.nearest_node)
    assert inside[made].all()
    np.testing.assert_array_equal(elem[made], found[made],
                                  err_msg="the element where the step ended")
    np.testing.assert_array_equal(elem[~made], -1, err_msg="no step, no element")


@every_family
def test_every_family_hands_over_the_same_depth_and_element(monkeypatch, name):
    """The depth is ``z + w dt`` whatever the bed, bit for bit that of the unfused function, and
    often below the nearest node; the element is that of the search at the end.
    Mutants, in each kernel and in each unfused function: the clamp left in; the element not
    written."""
    integrator, *_, walk, _terms_, runs = FAMILIES[name]
    mesh, bed = _stair(), _Recorder()
    state = _state(mesh, walk)
    calls = _spy(monkeypatch, *runs)
    out = _run(name, mesh, state, bed)
    assert calls == [runs[1]]
    (before, after), = bed.seen
    assert before is state and after is out
    made = _alive(out)
    assert made.sum() > 3500
    np.testing.assert_allclose(out.z[made], (state.z + W0 * DT)[made], rtol=1e-12,
                               err_msg="the depth without a bed")
    assert (out.z > mesh.depth[out.nearest_node])[made].sum() > 1000
    _check_elements(mesh, bed.elem, out)
    vel, _kw, plain = _arguments(mesh, name)
    room = np.full(state.n_particles, -1, dtype=np.int32)
    want = UNFUSED[integrator](state, vel, mesh, DT, 1.0, 0, True, end_elem=room, **plain)
    _same(out, want)
    assert_bitwise(bed.elem, room, "elements")
    if walk:
        assert_bitwise(bed.elem[made], out.elem[made], "elements of the walk")


@every_family
def test_without_bed_nothing_changes(name):
    """The step without ``bed`` is the one with it, clamped to the bed of the nearest node, and
    has the same bits in every other array.
    Mutants: the clamp left out for every call; a step with ``bed`` that changes a position."""
    mesh, bed = _stair(), _Recorder()
    state = _state(mesh, FAMILIES[name][4])
    free, held = _run(name, mesh, state, bed), _run(name, mesh, state)
    _same(held, free, but=("z",))
    assert_bitwise(held.z, clamp_depth(free.z, mesh.z_levels, free.nearest_node, mesh.depth,
                                       _alive(free)), "z")
    assert (held.z != free.z).sum() > 1000


@every_family
def test_the_surface_still_holds(name):
    """Water that rises: no particle leaves through the surface, with or without ``bed``.
    Mutant: the clamp at the surface left out together with that at the bed."""
    mesh, bed = _stair(), _Recorder()
    state = _state(mesh, FAMILIES[name][4])
    state = state.replace(z=0.3 * state.z)
    vel, kw, _plain = _arguments(mesh, name, w0=-W0)
    step = STEP[FAMILIES[name][0]]
    out = step(state, vel, mesh, DT, 1.0, bed=bed, **kw)
    _same(out, step(state, vel, mesh, DT, 1.0, **kw))
    made = _alive(out)
    assert (out.z[made] >= 0.0).all() and (out.z[made] == 0.0).sum() > 1000


@pytest.mark.parametrize("rounds", [2, 0])
@pytest.mark.parametrize("name", RK2_FUSED)
def test_flagged_and_spliced_particles_have_their_element(monkeypatch, name, rounds):
    """Where the compiled RK2 step finds no nearest node in its window it runs again with the
    right one, or (``rounds = 0``) the unfused step does it: the same depths and elements.
    Mutants, for the compiled and for the unfused repetition: the room not handed on; the
    elements of the repetition lost."""
    mesh, bed = _stair(cell=0.02), _Recorder()
    state = _state(mesh)
    spliced = _spy(monkeypatch, I, "_splice_exact_rerun")
    runs = _spy(monkeypatch, *FAMILIES[name][-1])
    monkeypatch.setattr(I, "_FLAG_HEAL_ROUNDS", rounds)
    out = _run(name, mesh, state, bed)
    assert (len(runs), len(spliced)) == ((3, 0) if rounds else (1, 1))
    want = _Recorder()
    _same(out, _run(name, _stair(), state, want))
    assert_bitwise(bed.elem, want.elem, "elements")
    _check_elements(mesh, bed.elem, out)


@every_family
def test_failed_particles_have_none(name):
    """No velocity (outside the mesh ``barycentric`` gives none, ``leastsq`` does), an end outside
    the mesh, a particle that is not alive: -1.
    Mutant: the element of the start, or the last one looked at, left there."""
    mesh, bed = _stair(), _Recorder()
    state = _state(mesh, FAMILIES[name][4])
    out = _run(name, mesh, state, bed)
    failed, dead = out.failure_reason != 0, ~state.alive_mask
    assert failed[:40].all() and failed[40:80].sum() > 5 and dead.sum() > 100
    want = (FailureReason.INTERPOLATION_FAILED if FAMILIES[name][1] == "node"
            else FailureReason.OUT_OF_BOUNDS)
    assert (out.failure_reason[:40] == want).sum() > 5
    np.testing.assert_array_equal(bed.elem[failed | dead], -1)
    assert_bitwise(out.z[failed], state.z[failed], "z")


@pytest.mark.parametrize("name", ["euler_driver", "rk2_driver", "euler_driver_unfused",
                                  "rk4_driver_unfused"])
def test_held_particles_have_none(name):
    """A velocity lock without ice under the particle holds it at the start of its step: -1, and
    its depth as it was; a free particle beside it has its element.
    Mutant: ``_hold_block`` leaves the element of the end that was given up."""
    integrator = FAMILIES[name][0]
    mesh, bed = _stair(), _Recorder()
    state = _state(mesh)
    alpha = (np.arange(state.n_particles) % 2).astype(float)
    none = np.zeros((2, mesh.n_nodes))
    ice = IceStreamRecords(times=np.array([-1e5, 1e5]), u=none, v=none, conc=none, thick=None,
                           thick_is_volume=False, scale=1.0, floor=0.15, band=1e-6)
    lock = LockTerms(alpha=alpha, kh_scale=None, records=ice, time_dir=1.0,
                     all_masked=np.zeros(state.n_particles, dtype=np.uint8))
    vel, kw, _plain = _arguments(mesh, name)
    out = STEP[integrator](state, vel, mesh, DT, 1.0, bed=bed,
                           **dict(kw, terms=_terms(integrator, lock)))
    held = (lock.all_masked == 1) & state.alive_mask
    assert held.sum() > 1500 and _alive(out)[held].all()
    np.testing.assert_array_equal(bed.elem[held], -1)
    assert_bitwise(out.z[held], state.z[held], "z")
    free = _alive(out) & ~held
    assert free.sum() > 1500
    _check_elements(mesh, bed.elem[free], out.replace(
        lon=out.lon[free], lat=out.lat[free], status=out.status[free],
        nearest_node=out.nearest_node[free]))


@pytest.mark.parametrize("name", ["euler_3d", "rk2_3d", "rk4_unfused", "rk2_driver"])
def test_the_rule_acts_between_the_flow_and_the_kicks(name):
    """``keep`` gets the end of the flow, before any random kick, and the kicks start from what
    it returns.  Mutants: ``keep`` after the kicks; what it returns not used."""
    mesh = _stair()
    state = _state(mesh)
    flow = _run(name, mesh, state, _Recorder())

    class Lift(_Recorder):
        def keep(self, before, after):
            super().keep(before, after)
            return after.replace(z=np.full(after.n_particles, 5.0))

        @property
        def end_elem(self):
            return self.elem

        def beds(self, _state, mask, *, elem=None):
            return np.full(mask.size, np.inf)               # every kick is made

    bed = Lift()
    kick = DiffusionStepArgs(scheme="uniform", kh_x=20.0, kh_y=20.0, seed=3, real_id=0, step_i=0)
    out = _run(name, mesh, state, bed, diffusion=kick)
    (_before, after), = bed.seen
    _same(after, flow)
    kept = _alive(out)                      # a kick out of the mesh ends a particle
    np.testing.assert_array_equal(out.z[kept], 5.0)
    assert (out.lon != after.lon)[kept].sum() > 3000


@pytest.mark.parametrize("integrator", list(STEP))
def test_no_particle_alive(integrator):
    """Nothing moves, and no element of the step before stays in the room.
    Mutant: the room asked for after the return of a step without a particle."""
    mesh, bed = _stair(), _Recorder()
    state = _state(mesh)
    state = state.replace(status=np.full_like(state.status, ParticleStatus.SETTLED))
    vel = _field(mesh, "node", "layer", 1)
    out = STEP[integrator](state, vel, mesh, DT, 1.0, bed=bed, uv_interp="barycentric")
    assert_bitwise(out.z, state.z, "z")
    np.testing.assert_array_equal(bed.elem, np.full(state.n_particles, -1))


@pytest.mark.parametrize("integrator", list(STEP))
def test_a_step_without_such_a_bed_refuses_it(integrator):
    """2-D fields, sigma layers and velocities on the cell sides.
    Mutant: ``bed`` dropped without a word."""
    mesh = _stair()
    state = _state(mesh)
    full = _field(mesh, "node", "layer", 1)
    flat = VelocityField(u=full.u[0], v=full.v[0], eta=full.eta, uv_layout="node")
    sides = VelocityField(u=full.u, v=np.empty(0), eta=full.eta, w=full.w, uv_layout="side")
    sigma = _build_grid_mesh(np.linspace(4.0, 6.0, 5), np.linspace(4.0, 6.0, 5))
    sigma.vertical_coord, sigma.sigma = "sigma", np.linspace(1.0, 0.0, K)
    for vel, where in ((flat, mesh), (sides, mesh), (full, sigma)):
        with pytest.raises(ValueError, match="^bed: only a 3-D step on z-levels"):
            STEP[integrator](state, vel, where, DT, 1.0, bed=_Recorder(),
                             uv_interp="barycentric")
