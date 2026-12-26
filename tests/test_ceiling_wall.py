"""The way of a particle along the face of an ice shelf, and the face of every step of the base in a
run with a horizontal random walk (``kelp.engine.ceiling``, ``kelp.engine.coast.along_the_ice``).

The mesh is that of ``tests/_cavity_case.py``: cells of 0.1 degree, each cut by the diagonal from
its south-west to its north-east corner.  Each test names in its docstring the change of the source
(mutant) that turns it red.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.numerics.ceiling import Ceiling, ceiling_of
from tests import _cavity_case as cavity
from tests._cavity_case import FRONT, STEP1
from tests.test_ceiling_step import LAT, RISE, _below, _ice_line, _mesh, _run, _step

M = 111120.0


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _mesh(cavity.build(tmp_path_factory.mktemp("mesh"), FRONT))


def _ice(mesh, top_of):
    """A ceiling with the base ``top_of(lon, lat)`` of the centre of each element; first layer 50 m."""
    nodes = mesh.elem_nodes
    top = np.asarray(top_of(mesh.nodes_lon[nodes].mean(axis=1), mesh.nodes_lat[nodes].mean(axis=1)),
                     dtype=float)
    return Ceiling(top=top, layer=np.full(top.size, 50.0))


def _keep(mesh, ceiling, start, end, every_step=False, **kw):
    from kelp.engine.ceiling import keep_below
    before, after = _step(mesh, start, end, **kw)
    more = {"every_step": True} if every_step else {}
    return keep_below(before, after, mesh, ceiling, **more)


# ---------------------------------------------------------------------------
# the rule on one state
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("walk", [False, True], ids=["local", "walk"])
def test_the_part_along_the_wall_is_kept(mesh, walk):
    """The front runs along 1 E.  The step ends 0.002 degrees behind it and 0.065 degrees farther
    north, in another element and nearer to another node: the particle keeps its longitude and gets
    the latitude, the depth, the node and the element of its new place.

    Old source: back at the start.  Mutants: the element or the nearest node of the start kept."""
    from kelp.engine.ceiling import WALL
    start, end = [0.999, 60.19, 5.0], [1.002, 60.255, 6.0]
    state, tops, what = _keep(mesh, ceiling_of(mesh), start, end, walk=walk)
    assert (what[0], tops[0], state.z[0]) == (WALL, 0.0, 6.0)
    assert state.lon[0] == 0.999 and state.lat[0] == pytest.approx(60.255, abs=1e-12)
    near = find_nearest_nodes(mesh, state.lon, state.lat)
    np.testing.assert_array_equal(state.nearest_node, near)
    here = find_containing_elements(mesh, state.lon, state.lat, near)[0]
    there = find_containing_elements(mesh, *np.array([start[:1], start[1:2]]), near)[0]
    assert here[0] != there[0]
    if walk:
        np.testing.assert_array_equal(state.elem, here)


def test_along_a_slanting_wall_in_metres(mesh):
    """The ice lies south-east of the diagonal from (1.0, 60.2) to (1.1, 60.3).  In metres the
    diagonal is 5520 m by 11112 m, not 1 by 1: a step of 300 m to the east goes 300 cos(a) m along
    it, with ``tan a`` the ratio of the two.

    Mutant: the plane of degrees (150 m to the east and 300 m to the north)."""
    ice = _ice(mesh, lambda x, y: np.where((x - 1.0 > y - 60.2) & (x > 1.0) & (y > 60.2), 100.0, 0.0))
    c = np.cos(np.radians(60.25))
    start = [1.049, 60.25, 5.0]
    state, _tops, what = _keep(mesh, ice, start, [1.049 + 300.0 / (M * c), 60.25, 5.0])
    a = np.arctan2(1.0, c)
    way = 300.0 * np.cos(a)
    assert what[0] == 1
    assert (state.lon[0] - 1.049) * M * c == pytest.approx(way * np.cos(a), abs=1e-6)
    assert (state.lat[0] - 60.25) * M == pytest.approx(way * np.sin(a), abs=1e-6)


def test_the_first_face_on_the_line_counts(mesh):
    """A particle at 120 m under a base of 50 m.  On its line come first a diagonal edge
    with the same base behind it, then an element with its base at 100 m, above the particle, and then
    the wall of 150 m along 1.1 E.

    Mutants: the first element under any ice; the edge of the last element on the line."""
    ice = _ice(mesh, lambda x, y: np.where(x > 1.1, 150.0, np.where(x > 1.0, 100.0, 50.0)))
    state, tops, what = _keep(mesh, ice, [0.96, 60.275, 120.0], [1.12, 60.29, 120.0], True)
    assert (what[0], tops[0], state.lon[0]) == (1, 50.0, 0.96)
    assert state.lat[0] == pytest.approx(60.29, abs=1e-12)


@pytest.mark.parametrize("why", ["ice", "land"])
def test_a_way_into_the_ice_or_off_the_mesh_is_not_made(mesh, why):
    """The ice begins at 1 E and north of 60.2 N at 0.9 E: the way along the wall at 1 E leads into
    the ice in the north.  Or the ice lies south-east of the diagonal from (1.0, 60.3) to (1.1, 60.4),
    where the mesh ends: the way along it leads over that edge.

    Mutants: the new place not looked at; the particle left outside."""
    if why == "ice":
        start, end = [0.999, 60.194], [1.004, 60.206]
        ice = _ice(mesh, lambda x, y: np.where((x > 1.0) | ((x > 0.9) & (y > 60.2)), 100.0, 0.0))
    else:
        start, end = [1.098, 60.3985], [1.11, 60.3985]
        ice = _ice(mesh, lambda x, y: np.where((x > 1.0) & (x - 1.0 > y - 60.3), 100.0, 0.0))
    state, tops, what = _keep(mesh, ice, [*start, 5.0], [*end, 7.0])
    assert (state.lon[0], state.lat[0], state.z[0]) == (*start, 7.0)
    assert (what[0], tops[0], state.status[0]) == (1, 0.0, S.ALIVE)


def test_steps_of_the_base_under_the_ice(mesh):
    """From a base of 60 m to one of 100 m, first layer 50 m.  Without a random walk the step of 40 m
    is followed; with one it is a wall.  A particle in open water beside the same base finds a wall in
    both cases.

    Old source: put on the base in all four.  Mutants: ``every_step`` not asked; the open water not
    asked."""
    from kelp.engine.ceiling import BASE, WALL
    for before_ice in (0.0, 60.0):
        ice = _ice(mesh, lambda x, y: np.where(x > 1.0, 100.0, before_ice))
        for every_step in (False, True):
            state, _tops, what = _keep(mesh, ice, [0.999, LAT, 70.0], [1.002, LAT, 70.0],
                                       every_step)
            follows = before_ice > 0.0 and not every_step
            assert what[0] == (BASE if follows else WALL)
            assert (state.lon[0], state.z[0]) == (
                (1.002, 100.0) if follows else (0.999, 70.0))


@pytest.mark.parametrize("every_step", [False, True])
def test_a_flat_base_is_no_wall(mesh, every_step):
    """A particle that rises to 20 m on its way below a flat base of 100 m into the next element
    goes on along the base: nothing is in its way there, however high it rose.

    Old source: held, 80 m being more than the first layer.  Mutant: the depth not limited by the
    base before the step."""
    from kelp.engine.ceiling import BASE
    ice = _ice(mesh, lambda x, y: np.full(x.shape, 100.0))
    state, _tops, what = _keep(mesh, ice, [0.999, LAT, 110.0], [1.002, LAT, 20.0], every_step)
    assert (what[0], state.lon[0], state.z[0]) == (BASE, 1.002, 100.0)


def test_floating_particle_goes_along_the_thinnest_ice(mesh):
    """Ice of 5 m, with and without a random walk.  Mutant: held at the start."""
    ice = _ice(mesh, lambda x, y: np.where(x > 1.0, 5.0, 0.0))
    for every_step in (False, True):
        state, _tops, what = _keep(mesh, ice, [0.999, LAT, 0.0], [1.002, LAT + 0.004, 0.0],
                                   every_step, status=S.SURFACED, reason=R.SURFACE_HIT)
        assert (what[0], state.lon[0], state.z[0], state.status[0]) == (1, 0.999, 0.0, S.SURFACED)
        assert state.lat[0] == pytest.approx(LAT + 0.004, abs=1e-12)


def test_the_way_along_leads_over_no_land(mesh):
    """Closed edges along 60.2 N, as beside an island one cell wide: the way along the wall at 1 E
    from 60.19 N to 60.21 N crosses them and is not made, although there is water at its end.

    Mutant: the way along the wall not followed from element to element."""
    from kelp.engine.coast import along_the_ice, water_neighbors
    place = [np.array([v]) for v in (0.999, 60.19, 1.002, 60.21)]
    near = find_nearest_nodes(mesh, *place[:2])
    elem = find_containing_elements(mesh, *place[:2], near)[0]
    south = mesh.nodes_lat[mesh.elem_nodes].mean(axis=1) < 60.2
    for closed in (False, True):
        behind = water_neighbors(mesh).copy()
        if closed:
            behind[(behind >= 0) & (south[behind] != south[:, None])] = -1
        lon, lat, found = along_the_ice(*place, elem, np.array([5.0]), ceiling_of(mesh).top,
                                        mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat, behind)
        assert (found[0], lon[0]) == (not closed, 0.999)
        assert lat[0] == pytest.approx(60.19 if closed else 60.21, abs=1e-12)


def test_over_the_date_line():
    """The same wall at 180 E: the particle stands 0.0005 degrees before it in the west, the line of
    a slanting face carries it over the date line.

    Mutant: the difference of the longitudes taken as it is."""
    from kelp.engine.coast import along_the_ice
    lon = np.array([179.99, -179.99, -179.99, 179.99])     # two triangles over 180 E
    lat = np.array([0.0, 0.0, 0.02, 0.02])
    tri = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    neighbors = np.array([[-1, -1, 1], [0, -1, -1]], dtype=np.int32)
    # from the north-western triangle against the diagonal, the south-eastern one is ice
    got = along_the_ice(np.array([179.9995]), np.array([0.01]), np.array([-179.9985]),
                        np.array([0.01]), np.array([1]), np.array([5.0]), np.array([100.0, 0.0]),
                        tri, lon, lat, neighbors)
    assert got[2][0]
    assert got[0][0] == pytest.approx(-179.9995, abs=1e-9)
    assert got[1][0] == pytest.approx(0.011, abs=1e-9)


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def test_water_flows_on_along_the_front(tmp_path):
    """0.05 m/s along the front and 0.01 m/s towards it, two days: the way along the front is that of
    the current, 8640 m, also for the particles that met the ice.

    Old source: they stand still from there on."""
    c = cavity.build(tmp_path, FRONT, u=0.01, v=0.05)
    n = 5
    seeds = np.c_[np.linspace(0.96, 0.999, n), np.full(n, 60.13), np.linspace(5.0, 45.0, n)]
    t, text = _run(c, tmp_path / "r", seeds, 97)
    _below(t, c)
    np.testing.assert_allclose((t.lat[:, -1] - t.lat[:, 0]) * M, 0.05 * 96 * 1800.0, atol=1.0)
    assert (t.lon <= 1.0).all() and (t.lon[1:, -1] > 0.995).all()
    assert _ice_line(text).startswith(f"ice shelf: {n - 1} particles stopped at its face (")


@pytest.mark.parametrize("draft", [STEP1, FRONT], ids=["thin", "thick"])
def test_the_outcome_at_the_surface_does_not_decide_at_the_front(tmp_path, draft):
    """A buoyant particle at the front goes the same way with ``to_surfaced`` and ``clamp_alive``.

    Old source: with ``clamp_alive`` it goes under the thin ice."""
    c = cavity.build(tmp_path, draft, u=0.1, v=0.02)
    got = {}
    for name in ("to_surfaced", "clamp_alive"):
        rise = {"buoyancy": {**RISE["buoyancy"], "surface_outcome": name}}
        got[name], _text = _run(c, tmp_path / name, [[0.95, 60.13, 0.0], [0.97, 60.13, 3.0]], 60,
                                modules=rise)
        _below(got[name], c)
    a, b = got.values()
    assert (a.lon[:, -1] > 0.99).all() and (a.lat[:, -1] > 60.14).all()
    for k in ("lon", "lat", "z"):
        np.testing.assert_allclose(getattr(a, k), getattr(b, k), rtol=0, atol=1e-9)


def test_a_random_walk_leads_nothing_through_the_face(tmp_path):
    """Water at rest, a horizontal random walk only: the depth of a particle never changes, so what
    begins above the base of 100 m stays in the open sea, and the water in the layers beside the base
    stays even on both sides.  Base: 100 m from 1 E on and 150 m from 1.3 E on.

    Old source: a third of the particles between 50 and 100 m lies on the base at the end.
    Mutant: ``every_step`` not passed on by the run (the step at 1.3 E)."""
    c = cavity.build(tmp_path, lambda x: np.where(x > 1.3, 150.0, np.where(x > 1.0, 100.0, 0.0)))
    rng = np.random.default_rng(5)
    n = 12000
    seeds = np.c_[rng.uniform(0.6, 1.7, n), rng.uniform(60.15, 60.25, n), rng.uniform(50.0, 200.0, n)]
    seeds = seeds[seeds[:, 2] > c.top_at(seeds[:, 0], seeds[:, 1])]
    walk = {"enabled": True, "scheme": "uniform", "seed": 3, "kh_zonal": 40.0, "kh_meridional": 0.0}
    t, _text = _run(c, tmp_path / "r", seeds, 100,
                    numerics={"diffusion": walk, "output_freq": 100})
    lon, z = t.lon[:, -1], t.z[:, -1]
    np.testing.assert_allclose(z, seeds[:, 2], rtol=0, atol=1e-6)      # the digits of the file
    assert (z >= c.top_at(lon, t.lat[:, -1])).all()
    per_degree = n / (1.1 * 150.0)                              # and per metre
    for x0, x1, z0, z1 in ((0.8, 1.0, 50.0, 100.0), (1.0, 1.3, 100.0, 150.0), (0.8, 1.0, 100.0, 150.0),
                           (1.0, 1.3, 150.0, 200.0), (1.3, 1.5, 150.0, 200.0)):
        expected = per_degree * (x1 - x0) * (z1 - z0)
        found = np.count_nonzero((lon > x0) & (lon < x1) & (z > z0) & (z < z1))
        assert abs(found - expected) < 4.0 * np.sqrt(expected), (x0, z0, found, expected)
