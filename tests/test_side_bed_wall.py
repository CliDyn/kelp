"""A closed side below the floor of the next cell is a wall for a whole step on cell sides in 3-D:
a particle that a long step, a middle stage or a velocity term carries over it goes on along it or
stays where the step began.  It is not lifted, and it does not end in the rock.

The wall is counted in layers.  Meshes in memory are the closed box of
``tests/test_nemo_cgrid3d.py``: the cell ``T(j, i)`` lies at ``D (i - 1) < lon < D i``,
``D (j - 1) < lat < D j``, with layers of 10 m.  Every test names the mutant that turns it red."""
import dataclasses

import numpy as np
import pytest

from kelp.core.config import MeshConfig
from kelp.core.geometry import METERS_PER_DEG_LAT, clamp_lat
from kelp.core.io import VelocityField
from kelp.core.mesh import find_nearest_nodes
from kelp.core.particles import ParticleStatus, make_state
from kelp.engine.coast import LAND_FIRST, NO_WAY, SLID, along_the_ice, water_neighbors
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.numerics.side_velocity import BED_GAP, level_coord, locate_cells, side_step_3d
from kelp.readers._sides import w_from_side_fluxes
from kelp.readers.nemo import NemoReader
from kelp.seedcheck import check_seeds, count_at_rest
from tests import test_nemo_cgrid3d as box
from tests import test_side_reader_contract as contract
from tests.test_nemo_cgrid import _field, _grid
from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY, _box, _elem
from tests.test_side_drift import _config, _run, _wind, the_reader  # noqa: F401  (registers the reader)
from tests.test_side_drift_3d import REST, _orca_3d
from tests.test_side_modules import _case

ALIVE = int(ParticleStatus.ALIVE)
SCHEMES = ["euler", "rk2", "rk4"]


def _levels(shallow, n=2, deep=K):
    """Wet levels of the box: ``n`` in the cells ``shallow`` (an index of (NY, NX)), else ``deep``."""
    out = np.full((NY, NX), deep)
    out[shallow] = n
    return out


def _still(mesh, stretch=None, ds=0.0):
    """Water at rest; ``ds``: ``w`` that sinks by that many full layers per second."""
    n = mesh.sides.vertical.n_layers
    return VelocityField(u=np.zeros((n, mesh.sides.n_sides)), v=np.empty(0),
                         eta=np.zeros(mesh.n_nodes), w=np.full((n + 1, mesh.n_elements), ds * DZ),
                         uv_layout="side", stretch=stretch)


def _push(dx, dy, dt=600.0):
    """The options of a step whose velocity term carries a particle by (dx, dy) degrees."""
    def hook(n, lon, lat, z, U, V, ok, mask):
        return (U + dx * METERS_PER_DEG_LAT * np.cos(np.deg2rad(lat)) / dt,
                V + dy * METERS_PER_DEG_LAT / dt, ok)
    return {"stage_hook": hook}


def _seeds(mesh, walk, lon, lat, z):
    state = make_state(*(np.array(a, dtype=np.float64) for a in (lon, lat, z)))
    return state.replace(elem=locate_cells(mesh, state.lon, state.lat)[0]) if walk else state


def _in_rock(mesh, state, stretch=None):
    """Alive in a wet cell at or below its floor."""
    e, ok, _ = locate_cells(mesh, state.lon, state.lat)
    levels = np.where(ok, mesh.sides.cell_levels[e], 0)
    s = level_coord(mesh, e, ok, z=state.z, stretch=stretch)
    return (state.status == ALIVE) & (levels > 0) & (s >= levels)


# ---------------------------------------------------------------------------
# one step with a push
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("walk", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_part_along_the_side_is_kept(scheme, walk):
    """Shallow water of 2 layers east of 5 D.  A push to the north-east: at 5 m it goes over the
    step, at 25 and 45 m only its part to the north is left, at the depth it had, to the last bit.
    The cell, the nearest node and the depth are those of the new place.
    Old source: the two end at 20 m less 1 mm.  Mutants: back to the start; the cell or the node of the
    end kept."""
    mesh = _box(_levels(np.s_[:, 6:]))[0]
    start = _seeds(mesh, walk, [4.9 * D] * 3, [1.8 * D] * 3, [5.0, 25.0, 45.0])
    end = side_step_3d(start, _still(mesh), mesh, 600.0, 1.0, scheme, _push(0.8 * D, 0.5 * D))
    np.testing.assert_array_equal(end.z, start.z)
    np.testing.assert_allclose(end.lon / D, [5.7, 4.9, 4.9], rtol=1e-9)
    np.testing.assert_allclose(end.lat / D, 2.3, rtol=1e-9)
    np.testing.assert_array_equal(end.lon[1:], start.lon[1:])
    np.testing.assert_array_equal(end.nearest_node, find_nearest_nodes(mesh, end.lon, end.lat))
    if walk:
        assert end.elem.tolist() == [_elem(mesh, 3, 6), _elem(mesh, 3, 5), _elem(mesh, 3, 5)]
    assert (end.status == ALIVE).all()


@pytest.mark.parametrize("walk", [False, True])
def test_into_a_corner_it_stays(walk):
    """Deep water ends in a corner, shallow in the north and in the east: a push to the north-east
    leaves the particle where the step began, with its node, its cell and its new depth.
    Old source: 20 m less 1 mm.  Mutant: the node and the cell of the end."""
    levels = _levels(np.s_[:, 6:])
    levels[3:] = 2
    mesh = _box(levels)[0]
    start = _seeds(mesh, walk, [4.9 * D], [1.9 * D], [25.0])
    end = side_step_3d(start, _still(mesh, ds=1e-4), mesh, 600.0, 1.0, "euler", _push(0.7 * D, 0.7 * D))
    assert (end.lon[0], end.lat[0]) == (start.lon[0], start.lat[0])
    assert 25.3 < end.z[0] < 26.0
    assert end.nearest_node[0] == find_nearest_nodes(mesh, start.lon, start.lat)[0]
    assert not walk or end.elem[0] == _elem(mesh, 2, 5)


def test_the_way_along_passes_no_closed_cell():
    """A shallow cell lies across the way along the wall, with deep water behind it: the particle
    stays at the start.  Mutant: only the end of the way looked at (``through`` infinite)."""
    levels = _levels(np.s_[:, 6:])
    levels[3, 5] = 2
    mesh = _box(levels)[0]
    start = make_state([4.9 * D], [1.6 * D], [25.0])
    end = side_step_3d(start, _still(mesh), mesh, 600.0, 1.0, "euler", _push(1.2 * D, 1.8 * D))
    assert (end.lon[0], end.lat[0], end.z[0]) == (start.lon[0], start.lat[0], 25.0)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_unequal_lowest_cells_are_no_wall(scheme):
    """Four layers on both sides, the lowest 40 m thick in the west and 8 m in the east: the push goes
    through and the particle keeps its share of the layer.  Mutant: a wall in metres."""
    bottom = np.full((NY, NX), 40.0)
    bottom[:, 6:] = 8.0
    mesh = _box(_levels(np.s_[:], 4), bottom)[0]
    start = make_state([4.9 * D] * 2, [2.5 * D] * 2, [40.0, 66.0])     # 0.25 and 0.9 of the layer
    end = side_step_3d(start, _still(mesh), mesh, 600.0, 1.0, scheme, _push(0.3 * D, 0.0))
    np.testing.assert_allclose(end.lon / D, 5.2, rtol=1e-9)
    np.testing.assert_allclose((end.z - 30.0) / 8.0, (start.z - 30.0) / 40.0, rtol=1e-12)


@pytest.mark.parametrize("J", [None, (1.1, 0.9)])
@pytest.mark.parametrize("pushed", [False, True])
def test_through_its_own_floor_beside_a_wall(J, pushed):
    """Three layers in the west, two in the east.  The step sinks from the level 2.75 to 3.10, through
    the floor of its cell, while it goes over the side: also there the side is a wall, and the particle
    lies on the bed of its own cell; with moving layers on that of the end of the step.
    Mutant: the layer of the end, 3, taken as it is -> on the bed of the shallow cell."""
    mesh = _box(_levels(np.s_[:, 6:], 2, 3))[0]
    first, last = (None, None) if J is None else (np.full(mesh.n_elements, j) for j in J)
    j0, j1 = (1.0, 1.0) if J is None else J
    start = make_state([4.9 * D], [2.5 * D], [27.5 * j0])
    vel = _still(mesh, first, ds=0.355 * j0 / 600.0)                # 0.35 on the area of this cell
    kwargs = {"stretch_end": last}
    if pushed:
        kwargs.update(_push(0.3 * D, 0.2 * D))
    else:
        vel.u[:, mesh.sides.cell_sides[_elem(mesh, 3, 5), :2]] = 0.3 * D * METERS_PER_DEG_LAT * j0 / 600.0
    end = side_step_3d(start, vel, mesh, 600.0, 1.0, "euler", kwargs)
    assert end.lon[0] == start.lon[0]
    np.testing.assert_allclose(end.lat[0] / D, 2.7 if pushed else 2.5, rtol=1e-9)
    np.testing.assert_allclose(end.z, 30.0 * j1 - BED_GAP, rtol=1e-14)


def test_its_own_floor_holds_it_first():
    """The same step where the way along the side leads into a cell of five layers: the particle comes
    there at the level of the floor it met, 30 m.  Mutant: the level of the end kept -> 31 m."""
    levels = _levels(np.s_[:, 6:], 2, 3)
    levels[4, :6] = K
    mesh = _box(levels)[0]
    start = make_state([4.9 * D], [2.8 * D], [27.5])
    end = side_step_3d(start, _still(mesh, ds=0.355 / 600.0), mesh, 600.0, 1.0, "euler",
                       _push(0.3 * D, 0.5 * D))
    np.testing.assert_allclose([end.lon[0] / D, end.lat[0] / D, end.z[0]], [4.9, 3.3, 30.0], rtol=1e-9)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_moving_layers(scheme):
    """The particle at the wall keeps its level, so its depth is that times the ``J`` of the end, in the
    cell it slides into: 15 % thinner there.  Mutant: the depth measured in the cell of the end of
    the step, or with the ``J`` of the start."""
    mesh = _box(_levels(np.s_[:, 6:]))[0]
    J0, J1 = np.full(mesh.n_elements, 1.1), np.full(mesh.n_elements, 0.9)
    J1[_elem(mesh, 3, 5)] = 0.85
    start = make_state([4.9 * D] * 2, [1.8 * D] * 2, [25.0 * 1.1, 45.0 * 1.1])
    end = side_step_3d(start, _still(mesh, J0), mesh, 600.0, 1.0, scheme,
                       {"vel_next": _still(mesh, J1), "dt_to_next": 600.0, "stretch_end": J1,
                        **_push(0.3 * D, 0.5 * D)})
    np.testing.assert_array_equal(end.lon, start.lon)
    np.testing.assert_allclose(end.lat / D, 2.3, rtol=1e-9)
    np.testing.assert_allclose(end.z, [25.0 * 0.85, 45.0 * 0.85], rtol=1e-12)


@pytest.mark.parametrize("walk", [False, True])
@pytest.mark.parametrize("pushed", [False, True])
def test_the_kicks_start_in_the_cell_of_the_new_place(walk, pushed):
    """With a random walk (here of no strength to speak of) the particle at the wall keeps its depth: the
    kicks fold at the bed of the cell it slid into.  In the flow alone the step is one of the
    current over the side.  Mutant: the cell of the end of the step handed to the kicks -> 20 m."""
    mesh = _box(_levels(np.s_[:, 6:]))[0]
    vel, kwargs = _still(mesh), {}
    if pushed:
        kwargs = _push(0.3 * D, 0.5 * D)
    else:       # what passes the west side of the cell only, and a long step
        vel.u[:, mesh.sides.cell_sides[_elem(mesh, 3, 5), 0]] = 0.8 * D * METERS_PER_DEG_LAT / 600.0
    start = _seeds(mesh, walk, [4.7 * D], [2.4 * D], [25.0])
    kick = DiffusionStepArgs("uniform", 1e-14, 1e-14, 0, 0, 0, az_const=1e-14)
    end = side_step_3d(start, vel, mesh, 1200.0 if pushed else 6000.0, 1.0, "euler",
                       {"diffusion": kick, **kwargs})
    np.testing.assert_allclose(end.z, 25.0, atol=1e-3)
    np.testing.assert_allclose(end.lon, start.lon, atol=1e-6)
    assert not walk or end.elem[0] == _elem(mesh, 4 if pushed else 3, 5)


def test_land_before_the_wall_is_left_to_the_coast():
    """The line of the step comes to a dry cell first and to the shallow water behind it: no wall; the
    end is that of the step, as before, for the rule of the coast to judge.  The other way round,
    the shallow cell first, it is one.  Mutant: the two not told apart -> the start in both."""
    levels = _levels(np.s_[:, 7:])
    levels[2, 6], levels[3, 6] = 0, 2
    mesh = _box(levels)[0]
    start = make_state([4.9 * D] * 2, [1.5 * D, 2.5 * D], [25.0] * 2)
    end = side_step_3d(start, _still(mesh), mesh, 600.0, 1.0, "euler", _push(1.4 * D, 0.1 * D))
    np.testing.assert_allclose(end.lon / D, [6.3, 4.9], rtol=1e-9)
    np.testing.assert_allclose(end.lat / D, [1.6, 2.6], rtol=1e-9)
    np.testing.assert_allclose(end.z, [20.0 - BED_GAP, 25.0], rtol=1e-12)
    alone = make_state(start.lon[:1], start.lat[:1], start.z[:1])
    alone = side_step_3d(alone, _still(mesh), mesh, 600.0, 1.0, "euler", _push(1.4 * D, 0.1 * D))
    assert (alone.lon[0], alone.lat[0], alone.z[0]) == (end.lon[0], end.lat[0], end.z[0])


def test_the_flow_over_land_into_shallow_water():
    """A long step of the current alone leads over a dry cell into the shallow water behind it: nobody
    judges its line in such a run, and the particle goes onto the bed there.
    Old source: at rest at 25 m, below the floor of 20 m."""
    levels = _levels(np.s_[:, 7:])
    levels[2, 6] = 0
    mesh = _box(levels)[0]
    vel = _still(mesh)
    # through the west side of the start cell only
    vel.u[:, mesh.sides.cell_sides[_elem(mesh, 2, 5), 0]] = 1.0
    start = make_state([4.02 * D], [1.5 * D], [25.0])
    dt = 2.2 * D * METERS_PER_DEG_LAT / 0.98
    end = side_step_3d(start, vel, mesh, dt, 1.0, "euler", {})
    assert 6.0 < end.lon[0] / D < 7.0
    assert not _in_rock(mesh, end).any(), f"at rest at {end.z[0]} m"
    np.testing.assert_allclose(end.z, 20.0 - BED_GAP, rtol=1e-12)


def test_the_answers_of_the_way_along():
    """``along_the_ice`` with the bed: slid; a wall and no way along it; land first; nothing met; no start."""
    levels = _levels(np.s_[:, 7:])
    levels[2, 6], levels[3, 6] = 0, 2
    mesh = _box(levels)[0]
    lon0, lat0 = np.full(5, 4.9 * D), np.array([2.5, 2.5, 1.5, 2.5, 2.5]) * D
    lon1, lat1 = np.array([5.3, 5.8, 6.3, 4.5, 5.3]) * D, np.array([2.8, 4.2, 1.5, 2.5, 2.5]) * D
    elem = np.array([_elem(mesh, 3, 5)] * 2 + [_elem(mesh, 2, 5), _elem(mesh, 3, 5), -1])
    depth = np.full(5, -3.0)
    lon, lat, found = along_the_ice(
        lon0, lat0, lon1, lat1, elem, depth, mesh.sides.level_tops, mesh.elem_nodes, mesh.nodes_lon,
        mesh.nodes_lat, water_neighbors(mesh), depth)
    assert found.dtype == np.int8
    assert found.tolist() == [SLID, NO_WAY, LAND_FIRST, NO_WAY, NO_WAY]
    np.testing.assert_array_equal(lon, lon0)
    np.testing.assert_allclose(lat / D, [2.8, 2.5, 1.5, 2.5, 2.5], rtol=1e-12)
    np.testing.assert_array_equal(lat[1:], lat0[1:])


def test_a_fold_of_the_grid_ends_at_the_start_at_worst(tmp_path):
    """Pushes in all directions around the north fold and the seam of a tripolar grid, whose cells
    turn round there, over floors of one or two layers.  Whoever is in the lower layer keeps its depth to
    the last bit and never lies over the shallow floor: it slid or is back at the start.
    Old source: hundreds end on the bed of a shallow cell."""
    _orca_3d(tmp_path, 1, 600.0)
    mesh = NemoReader.load_mesh(MeshConfig(type="nemo", meshpath=str(tmp_path / "mesh_mask.nc"),
                                           options={"nemo_grid": "cgrid"}))
    rng = np.random.default_rng(5)
    levels = mesh.sides.cell_levels.copy()
    levels[:mesh.sides.n_wet] = rng.integers(1, 3, mesh.sides.n_wet)
    mesh.sides = dataclasses.replace(mesh.sides, cell_levels=levels)
    n = 20_000
    lon, lat = rng.uniform(-2.0, 2.0, n), rng.uniform(-0.5, 0.5, n)
    e, ok, _ = locate_cells(mesh, lon, lat)
    use = ok & (levels[e] == 2) & (np.hypot(np.abs(lon) - 1.0, lat) > 0.35)      # not at the land of the poles
    start = make_state(lon[use], lat[use], np.full(use.sum(), 15.0))
    way = rng.uniform(-0.2, 0.2, (2, use.sum()))
    end = side_step_3d(start, _still(mesh), mesh, 600.0, 1.0, "euler", _push(*way))
    e, ok, _ = locate_cells(mesh, end.lon, end.lat)
    wet = ok & (levels[e] > 0) & (end.status == ALIVE)
    back = (end.lon == start.lon) & (end.lat == start.lat)
    straight = (np.isclose(end.lon, start.lon + way[0], atol=1e-9)
                & np.isclose(end.lat, start.lat + way[1], atol=1e-9))
    assert wet.sum() > 4000 and (wet & back).sum() > 150 and (wet & ~back & ~straight).sum() > 150
    np.testing.assert_array_equal(end.z[wet], 15.0)
    assert (levels[e[wet]] == 2).all()


# ---------------------------------------------------------------------------
# the flow alone
# ---------------------------------------------------------------------------

def _noise(mesh, speed, seed=0):
    """A steady flow with another speed at every open side and ``w`` from continuity."""
    rng = np.random.default_rng(seed)
    s = mesh.sides
    u = np.where(np.arange(K)[:, None] < s.side_levels, rng.normal(0.0, speed, (K, s.n_sides)), 0.0)
    return VelocityField(u=u, v=np.empty(0), eta=np.zeros(mesh.n_nodes),
                         w=w_from_side_fluxes(u, s), uv_layout="side")


def test_a_rising_middle_stage_over_the_side():
    """The lowest layer of the deep water is 1 m thick, the one above it 10 m, and the water rises at
    one speed: the middle stage of RK2 rises by 0.15 levels into the layer above, where the current
    goes over the side, the end by 0.03 only and is below the floor of the shallow cell.  It stays at
    the start of the horizontal way and rises.  Old source: over the side, at rest below its floor."""
    bottom = np.where(np.arange(NX) < 6, 1.0, DZ) * np.ones((NY, NX))
    mesh = _box(_levels(np.s_[:, 6:], 2, 3), bottom)[0]
    vel = _still(mesh, ds=-0.03 / 600.0)
    vel.u[1, mesh.sides.cell_sides[_elem(mesh, 3, 5), :2]] = 0.3 * D * METERS_PER_DEG_LAT / 600.0
    state = make_state([4.9 * D], [2.5 * D], [20.05])
    end = side_step_3d(state, vel, mesh, 600.0, 1.0, "rk2", {})
    assert not _in_rock(mesh, end).any(), f"at rest below the floor at {end.lon[0] / D} D"
    assert end.lon[0] == state.lon[0]
    np.testing.assert_allclose(end.z, 20.02, atol=1e-3)
    after = side_step_3d(end, vel, mesh, 600.0, 1.0, "euler", {})
    assert after.z[0] < 20.0                                        # it goes on


@pytest.mark.parametrize("walk", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_step_that_rises_past_a_level_does_not_end_in_the_rock(scheme, walk):
    """A rough bed and a steady flow with another speed at every side, 60 long steps: no particle that
    started in the water comes to rest at or below a floor, neither over a side nor through the
    floor of its own cell.  Old source: many do, for good.
    Mutants: the wall in steps with a term only; the rule for the floor left out."""
    rng = np.random.default_rng(1)
    mesh = _box(rng.integers(2, K + 1, (NY, NX)))[0]
    vel = _noise(mesh, 0.15)
    n = 4000
    x, y = rng.uniform(1.01, NX - 1.01, n) * D, rng.uniform(1.01, NY - 1.01, n) * D
    levels = mesh.sides.cell_levels[locate_cells(mesh, x, y)[0]]
    state = _seeds(mesh, walk, x, y, rng.uniform(0.0, 0.999, n) * levels * DZ)
    wet = levels > 0
    assert not _in_rock(mesh, state).any()
    for _ in range(60):
        state = side_step_3d(state, vel, mesh, 3000.0, 1.0, scheme, {})
    rock = _in_rock(mesh, state)
    assert not rock.any(), f"{rock.sum()} of {n} at rest at or below a floor"
    assert (state.status == ALIVE).all() and np.abs(state.lon - x)[wet].mean() > 0.2 * D


@pytest.mark.parametrize("moving", [False, True])
@pytest.mark.parametrize("walk", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_through_its_own_floor_it_goes_on(scheme, walk, moving):
    """In the first step the water sinks at one speed, also at the floor of 50 m, and carries a particle
    through it: the particle lies on the bed of the end of the step, 1 mm above the floor, and in the
    second step it goes on with the water of the lowest layer.  One that was released below the floor
    stays where it is, on its level.
    Old source: the first rests below the floor for good.  Mutants: the rule left out; the
    seed below the floor lifted."""
    mesh = _box()[0]
    J = [np.full(mesh.n_elements, j) for j in ((1.1, 0.9, 0.95) if moving else (1.0, 1.0, 1.0))]
    u = np.where(np.arange(mesh.sides.n_sides) < mesh.reader_data.u_faces.size, 0.1, 0.0) * np.ones((K, 1))
    state = start = _seeds(mesh, walk, [4.2 * D] * 2, [2.5 * D] * 2, np.array([49.5, 53.0]) * J[0][0])
    for i, sinks in enumerate((0.07 / 600.0, 0.0)):
        now, then = (dataclasses.replace(_still(mesh, j if moving else None, ds=sinks), u=u) for j in J[i:i + 2])
        before = state
        state = side_step_3d(state, now, mesh, 600.0, 1.0, scheme, {
            "vel_next": then, "dt_to_next": 600.0, "stretch_end": then.stretch})
        np.testing.assert_allclose(state.z, [50.0 * J[i + 1][0] - BED_GAP, 53.0 * J[i + 1][0]], rtol=2e-6)
        assert state.z[0] < 50.0 * J[i + 1][0]
        assert state.lon[1] == pytest.approx(start.lon[1], abs=1e-13)
    assert (state.lon[0] - before.lon[0]) * METERS_PER_DEG_LAT > 0.9 * 60.0        # 0.1 m/s, 600 s


def test_a_level_that_rounds_onto_the_floor():
    """The water sinks at 41 speeds that bring a particle to within some last digits of the floor of 41 m; the
    lowest layer is 1 m thick.  A level just above the floor can be the depth of the floor in metres, where a
    particle would rest for good.  All go on in the next step.
    Mutant: only the level looked at at the end of the step."""
    mesh = _box(None, np.full((NY, NX), 1.0))[0]
    u = np.where(np.arange(mesh.sides.n_sides) < mesh.reader_data.u_faces.size, 0.1, 0.0) * np.ones((K, 1))
    start = _seeds(mesh, False, [4.2 * D], [2.5 * D], [40.5])

    def step(state, ds):
        vel = dataclasses.replace(_still(mesh, ds=ds), u=u)
        return side_step_3d(state, vel, mesh, 600.0, 1.0, "euler", {})
    ds = 6e-5 * 0.5 / (step(start, 6e-5).z[0] - 40.5)                          # to the floor
    ends = [step(start, ds * (1.0 + k * 2.0 ** -52)) for k in range(-20, 21)]
    assert all(step(end, 0.0).lon[0] > end.lon[0] for end in ends)


@pytest.mark.parametrize("deep", ["east", "west"])
@pytest.mark.parametrize("walk", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_flow_goes_on_along_a_closed_side(monkeypatch, scheme, walk, deep):
    """A steady current towards a closed side that runs at 30 degrees to the north, and 100 times slower
    along it.  It brings the particle as near to the side as the tolerance of the search, where the
    shallow cell is found first: the particle is in the deep cell all the same and goes on with the
    current along the side.  Old source: at rest below the floor for good.
    Mutants: the cell of the search at the end of the step, at its start, at a stage."""
    monkeypatch.setattr(box, "_grid", lambda ny, nx: _grid(ny, nx, 30.0))
    west = np.arange(NX) <= 3
    mesh = _box(np.where(west if deep == "east" else ~west, 2, K) * np.ones((NY, 1), int))[0]
    u, v = np.zeros((2, K, NY, NX))
    if deep == "east":
        u[2:, 1:-1, 4:6], v[2:, 1:-2, 4] = -0.2, 0.002
    else:
        u[2:, 1:-1, 1:3], v[2:, 1:-2, 3] = 0.2, 0.002
    vel = _field(mesh, u, v, np.zeros((K + 1, NY, NX)))
    a = np.deg2rad(30.0)
    x, y = (3.3 if deep == "east" else 2.7) * D, np.linspace(2.2, 2.4, 20) * D
    state = _seeds(mesh, walk, x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a),
                   np.full(20, 25.0))
    for n in range(700):
        if n == 600:
            late = state
        state = side_step_3d(state, vel, mesh, 1800.0, 1.0, scheme, {})
    across = np.abs(state.lon * np.cos(a) + state.lat * np.sin(a) - 3.0 * D) / D
    along = (state.lat - late.lat) / np.cos(a) * METERS_PER_DEG_LAT / (100 * 1800.0)
    np.testing.assert_allclose(along, 0.002, rtol=0.05, err_msg="m/s along the side")
    assert across.max() < 1e-6
    np.testing.assert_array_equal(state.z, 25.0)


@pytest.mark.parametrize("walk", [False, True])
def test_a_push_from_the_side_itself(monkeypatch, walk):
    """The same slanting side, the deep water east of it: a particle nearer to it than the tolerance of
    the search is pushed against it and goes on along it.  Mutant: the cell of the search at the new
    place, which is the shallow one -> back to the start."""
    monkeypatch.setattr(box, "_grid", lambda ny, nx: _grid(ny, nx, 30.0))
    mesh = _box(np.where(np.arange(NX) <= 3, 2, K) * np.ones((NY, 1), int))[0]
    a = np.deg2rad(30.0)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    start = _seeds(mesh, walk, *(turn @ np.array([[3.0 + 1e-8], [2.3]]) * D), [25.0])
    end = side_step_3d(start, _still(mesh), mesh, 600.0, 1.0, "euler", _push(*turn @ [-0.3 * D, 0.4 * D]))
    x, y = turn.T @ np.concatenate([end.lon, end.lat]) / D
    np.testing.assert_allclose([x, y], [3.0, 2.7], atol=1e-3)
    assert end.z[0] == 25.0


@pytest.mark.parametrize("walk", [False, True])
def test_a_held_particle_stays_in_its_cell(monkeypatch, walk):
    """The same particle, held by a velocity lock, under layers that move: its level is that of the deep
    cell, whose layers are stretched by 1.1, not that of the shallow one, which the search finds and
    whose layers shrink to 0.9.  Mutant: the cell of the search at the end of the step."""
    monkeypatch.setattr(box, "_grid", lambda ny, nx: _grid(ny, nx, 30.0))
    levels = np.where(np.arange(NX) <= 3, 2, K) * np.ones((NY, 1), int)
    mesh = _box(levels)[0]
    a, x, y = np.deg2rad(30.0), (3.0 + 1e-8) * D, 2.3 * D
    start = _seeds(mesh, walk, [x * np.cos(a) - y * np.sin(a)], [x * np.sin(a) + y * np.cos(a)], [25.0])
    end = side_step_3d(start, _still(mesh, np.ones(mesh.n_elements)), mesh, 600.0, 1.0, "euler", {
        "final_hook": lambda lon, lat, s, failed: np.array([True]),
        "stretch_end": np.where(mesh.sides.cell_levels == 2, 0.9, 1.1)})
    assert end.lon[0] == start.lon[0] and end.z[0] == pytest.approx(27.5, rel=1e-12)


def test_a_seed_at_a_closed_side_is_in_the_water(monkeypatch):
    """A seed on the line between a cell of 20 m and one of 50 m is where the first step has it: at 25 m in
    the water, at 55 m below the floor.  Mutant: the cell of the search, the shallow one."""
    monkeypatch.setattr(box, "_grid", lambda ny, nx: _grid(ny, nx, 30.0))
    mesh = _box(np.where(np.arange(NX) <= 3, 2, K) * np.ones((NY, 1), int))[0]
    a, x, y = np.deg2rad(30.0), (3.0 + 1e-8) * D, 2.3 * D
    seeds = _seeds(mesh, False, [x * np.cos(a) - y * np.sin(a)] * 2, [x * np.sin(a) + y * np.cos(a)] * 2, [25.0, 55.0])
    seeds = seeds.replace(nearest_node=find_nearest_nodes(mesh, seeds.lon, seeds.lat))
    check = check_seeds(mesh, seeds.lon, seeds.lat, seeds.z, three_d=True)
    assert (check.below, check.first_below, check.excess_m) == (1, 1, 5.0)
    assert count_at_rest(mesh, seeds, three_d=True) == 1


@pytest.mark.parametrize("stretch", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_zero_term_has_the_same_bits(scheme, stretch):
    """In a rough bed with walls all about, a term of zero gives the bits of the step without one; the
    one difference left are particles in the last millimetre above the floor.
    Mutants: the wall, or the rule for the floor, in steps with a term only."""
    rng = np.random.default_rng(2)
    mesh = _box(rng.integers(2, K + 1, (NY, NX)))[0]
    J = np.where(mesh.sides.cell_levels > 0, rng.uniform(0.9, 1.1, mesh.n_elements), 1.0) if stretch else None
    vel = dataclasses.replace(_noise(mesh, 0.3), stretch=J)
    n = 4000
    x, y = rng.uniform(1.01, NX - 1.01, n) * D, rng.uniform(1.01, NY - 1.01, n) * D
    cell = locate_cells(mesh, x, y)[0]
    state = make_state(x, y, rng.uniform(0.0, 0.99, n) * mesh.sides.cell_levels[cell] * DZ
                       * (1.0 if J is None else J[cell]))
    bare = side_step_3d(state, vel, mesh, 3000.0, 1.0, scheme, {})
    zero = side_step_3d(state, vel, mesh, 3000.0, 1.0, scheme, _push(0.0, 0.0))
    for name in ("lon", "lat", "u", "v", "w", "status", "nearest_node"):
        np.testing.assert_array_equal(getattr(zero, name), getattr(bare, name), err_msg=name)
    other = zero.z != bare.z
    assert other.sum() < 5
    e, ok, _ = locate_cells(mesh, bare.lon, bare.lat)
    s = level_coord(mesh, e, ok, z=bare.z, stretch=J)
    assert np.abs(s[other] - mesh.sides.cell_levels[e[other]] + 1e-4).max(initial=0.0) < 1.2e-4


# ---------------------------------------------------------------------------
# a run
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("search", ["local", "walk"])
def test_a_push_over_a_step_goes_along_it(tmp_path, monkeypatch, search):
    """Wind that reaches down to 10 m carries particles north-east from 8 m of water to a ledge with the
    floor at 2 m (partial lowest cells).  At 0.5 m it goes on over the ledge; at 4.5 m the particle
    never comes onto it, keeps its depth and goes north with the whole northern part of the wind.
    Old source: lifted to 2 m less 1 mm."""
    dz = np.array([1.0, 2.0, 3.0, 4.0])
    levels = np.full((2 * contract.N, 2 * contract.N), 4)
    levels[contract.N + 3:] = 2
    _case(tmp_path, monkeypatch, REST, levels=levels, bottom=0.5 * dz[levels - 1], dz=dz, dt_file=86400)
    more = _wind(tmp_path, 10.0, 10.0, span=86400)
    more["modules"]["windage"]["depth"] = 10.0
    seeds = np.array([[2.3, 5.5, 0.5], [2.3, 5.5, 4.5]])
    x, y, out, _ = _run(_config(tmp_path, "ledge", seeds, more, n_steps=20, three_d=True, elem_search=search))
    assert (out["status"] == ALIVE).all()
    assert out["z"][1].min() > 4.0, f"lifted to {out['z'][1].min()} m"
    assert x[0, -1] > 5.0 and 2.8 < x[1, -1] < 3.0
    np.testing.assert_array_equal(out["z"], np.repeat(seeds[:, 2:], 20, axis=1))
    np.testing.assert_allclose(np.diff(y[1]) * contract.M, 0.3 * (1 - 4.5 / 10.0) * 3600.0, rtol=1e-6)
    held = np.flatnonzero(np.diff(x[1]) == 0)
    assert held.size > 10 and (np.diff(held) == 1).all()
