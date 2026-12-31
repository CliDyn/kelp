"""The way of a particle along the face of an ice shelf, the kicks of a horizontal random walk that
end in the ice, and particles on an edge or a node of the front (``kelp.engine.ceiling``,
``kelp.engine.coast.along_the_ice``, ``kelp.numerics.ceiling.tops_at``).

The mesh is that of ``tests/_cavity_case.py``: cells of 0.1 degree, each cut by the diagonal from
its south-west to its north-east corner.  Each test names in its docstring the change of the source
(mutant) that turns it red.
"""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.numerics.ceiling import Ceiling, ceiling_of
from tests import _cavity_case as cavity
from tests import _shelf_case as case
from tests._cavity_case import FRONT, STEP1
from tests.test_ceiling_step import LAT, RISE, _bed, _below, _ice_line, _mesh, _run, _step

M = 111120.0


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    return _mesh(cavity.build(tmp_path_factory.mktemp("mesh"), FRONT))


def _ice(mesh, top_of, layer=50.0):
    """A ceiling with the base ``top_of(lon, lat)`` of the centre of each element and one thickness
    of the first layer, m."""
    nodes = mesh.elem_nodes
    top = np.asarray(top_of(mesh.nodes_lon[nodes].mean(axis=1), mesh.nodes_lat[nodes].mean(axis=1)),
                     dtype=float)
    return Ceiling(top=top, layer=np.full(top.size, layer))


def _keep(mesh, ceiling, start, end, **kw):
    from kelp.engine.ceiling import keep_below
    before, after = _step(mesh, start, end, **kw)
    return keep_below(before, after, mesh, ceiling, _bed(mesh, after))


def _refuse(mesh, ceiling, start, end, tops=0.0, **kw):
    """The kick from ``start`` to ``end``: ``(state, tops, refused)`` and the state before it."""
    from kelp.engine.ceiling import refuse_kicks
    before, after = _step(mesh, start, end, **kw)
    before = before.replace(nearest_node=find_nearest_nodes(mesh, before.lon, before.lat))
    return *refuse_kicks(before, after, mesh, ceiling, np.full(before.n_particles, tops),
                         _bed(mesh, after)), before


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
    ice = _ice(mesh, lambda x, y: np.where(x > 1.1, 150.0, np.where(x > 1.0, 100.0, 50.0)), 20.0)
    state, tops, what = _keep(mesh, ice, [0.96, 60.275, 120.0], [1.12, 60.29, 120.0])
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
    """From a base of 60 m to one of 100 m, first layer 50 m: the step of 40 m is followed.  A particle
    in open water beside the same base finds a wall.

    Mutant: the open water not asked."""
    from kelp.engine.ceiling import BASE, WALL
    for before_ice, does, place in ((0.0, WALL, (0.999, 70.0)), (60.0, BASE, (1.002, 100.0))):
        ice = _ice(mesh, lambda x, y: np.where(x > 1.0, 100.0, before_ice))
        state, _tops, what = _keep(mesh, ice, [0.999, LAT, 70.0], [1.002, LAT, 70.0])
        assert what[0] == does and (state.lon[0], state.z[0]) == place


def test_a_flat_base_is_no_wall(mesh):
    """A particle that rises to 20 m on its way below a flat base of 100 m into the next element
    goes on along the base: nothing is in its way there, however high it rose.

    Mutant: the depth not limited by the base before the step (held, 80 m being more than the first
    layer)."""
    from kelp.engine.ceiling import BASE
    ice = _ice(mesh, lambda x, y: np.full(x.shape, 100.0))
    state, _tops, what = _keep(mesh, ice, [0.999, LAT, 110.0], [1.002, LAT, 20.0])
    assert (what[0], state.lon[0], state.z[0]) == (BASE, 1.002, 100.0)


def test_floating_particle_goes_along_the_thinnest_ice(mesh):
    """Ice of 5 m.  Mutant: held at the start."""
    ice = _ice(mesh, lambda x, y: np.where(x > 1.0, 5.0, 0.0))
    state, _tops, what = _keep(mesh, ice, [0.999, LAT, 0.0], [1.002, LAT + 0.004, 0.0],
                               status=S.SURFACED, reason=R.SURFACE_HIT)
    assert (what[0], state.lon[0], state.z[0], state.status[0]) == (1, 0.999, 0.0, S.SURFACED)
    assert state.lat[0] == pytest.approx(LAT + 0.004, abs=1e-12)


@pytest.mark.parametrize("walk", [False, True], ids=["local", "walk"])
def test_a_kick_into_the_ice_is_refused_as_a_whole(mesh, walk):
    """From 40 m in the open sea into the ice, and from 70 m below a base of 60 m to one of 100 m, a step
    lower than the first layer: both particles stay where they were, with the node, the element and
    the top of that place, none of the way along the wall kept.  A kick along the front, one below
    the base and one out to the open sea are made.

    Mutants: the part along the wall kept; a step of one layer followed; the tops of the refused place."""
    ice = _ice(mesh, lambda x, y: np.where(x > 1.5, 100.0, np.where(x > 1.0, 60.0, 0.0)))
    start = [[0.999, 60.19, 40.0], [1.499, 60.19, 70.0], [0.999, 60.19, 40.0], [0.999, 60.19, 80.0],
             [1.002, 60.19, 70.0]]
    end = [[1.002, 60.255, 40.0], [1.502, 60.255, 70.0], [0.998, 60.255, 40.0], [1.002, 60.255, 80.0],
           [0.999, 60.255, 70.0]]
    state, tops, refused, before = _refuse(mesh, ice, start, end, tops=-1.0, walk=walk)
    np.testing.assert_array_equal(refused, [True, True, False, False, False])
    np.testing.assert_array_equal(np.c_[state.lon, state.lat, state.z],
                                  np.where(refused[:, None], start, end))
    np.testing.assert_array_equal(tops, [-1.0, -1.0, 0.0, 60.0, 0.0])
    near = find_nearest_nodes(mesh, state.lon, state.lat)
    np.testing.assert_array_equal(state.nearest_node, near)
    if walk:
        np.testing.assert_array_equal(
            state.elem, find_containing_elements(mesh, state.lon, state.lat, near)[0])


def test_kicks_of_floating_and_of_failed_particles(mesh):
    """What floats is refused by the thinnest ice; a particle that its kick took off the mesh stays
    ``OUTSIDE``.  No kick at all gives the same objects.

    Mutants: the depth asked of a floating one; every status looked at."""
    from kelp.engine.ceiling import refuse_kicks
    ice = _ice(mesh, lambda x, y: np.where(x > 1.0, 5.0, 0.0))
    way = [0.999, LAT, 6.0], [1.002, LAT, 6.0]
    for status, held in ((S.SURFACED, True), (S.ALIVE, False), (S.OUTSIDE, False)):
        state, _tops, refused, _b = _refuse(mesh, ice, *way, status=status, reason=R.SURFACE_HIT)
        assert (refused[0], state.lon[0], state.status[0]) == (held, 0.999 if held else 1.002, status)
    tops = np.zeros(1)
    same = refuse_kicks(state, state, mesh, ice, tops, _bed(mesh, state))
    assert same[0] is state and same[1] is tops and not same[2].any()


def test_the_way_along_leads_over_no_land(mesh):
    """Closed edges along 60.2 N, as beside an island one cell wide: the way along the wall at 1 E
    from 60.19 N to 60.21 N crosses them and is not made, although there is water at its end.

    Mutant: the way along the wall not followed from element to element."""
    from kelp.engine.coast import SLID, along_the_ice, water_neighbors
    place = [np.array([v]) for v in (0.999, 60.19, 1.002, 60.21)]
    near = find_nearest_nodes(mesh, *place[:2])
    elem = find_containing_elements(mesh, *place[:2], near)[0]
    south = mesh.nodes_lat[mesh.elem_nodes].mean(axis=1) < 60.2
    for closed in (False, True):
        behind = water_neighbors(mesh).copy()
        if closed:
            behind[(behind >= 0) & (south[behind] != south[:, None])] = -1
        lon, lat, found = along_the_ice(*place, elem, np.array([5.0]), ceiling_of(mesh).top,
                                        mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat, behind,
                                        np.array([np.inf]))
        assert (found[0] == SLID, lon[0]) == (not closed, 0.999)
        assert lat[0] == pytest.approx(60.19 if closed else 60.21, abs=1e-12)


def test_over_the_date_line():
    """The same wall at 180 E: the particle stands 0.0005 degrees before it in the west, the line of
    a slanting face carries it over the date line.

    Mutant: the difference of the longitudes taken as it is."""
    from kelp.engine.coast import SLID, along_the_ice
    lon = np.array([179.99, -179.99, -179.99, 179.99])     # two triangles over 180 E
    lat = np.array([0.0, 0.0, 0.02, 0.02])
    tri = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
    neighbors = np.array([[-1, -1, 1], [0, -1, -1]], dtype=np.int32)
    # from the north-western triangle against the diagonal, the south-eastern one is ice
    got = along_the_ice(np.array([179.9995]), np.array([0.01]), np.array([-179.9985]),
                        np.array([0.01]), np.array([1]), np.array([5.0]), np.array([100.0, 0.0]),
                        tri, lon, lat, neighbors, np.array([np.inf]))
    assert got[2][0] == SLID
    assert got[0][0] == pytest.approx(-179.9995, abs=1e-9)
    assert got[1][0] == pytest.approx(0.011, abs=1e-9)


# ---------------------------------------------------------------------------
# the ice and the bed
# ---------------------------------------------------------------------------

def _with_bed(mesh, bed_of):
    """The mesh with the bed ``bed_of(lon, lat)`` (m) of the centre of each element."""
    nodes = mesh.elem_nodes
    bed = np.asarray(bed_of(mesh.nodes_lon[nodes].mean(axis=1), mesh.nodes_lat[nodes].mean(axis=1)), dtype=float)
    return replace(mesh, metadata={**mesh.metadata, "elem_bed": bed})


@pytest.mark.parametrize("walk", [False, True], ids=["local", "walk"])
def test_between_ice_and_bed(mesh, walk):
    """North of 60.2 N the bed lies at 20 m.  At 40 m the way along the front leads into the ground there:
    back to the start of the step.  At 10 m it is made.  The rule of the bed gets the elements of both
    places.

    Mutants: the bed at the new place not looked at; the elements of the ends left in the rule."""
    from kelp.engine.ceiling import WALL, keep_below
    shallow = _with_bed(mesh, lambda x, y: np.where(y > 60.2, 20.0, 400.0))
    start = [[0.999, 60.19, 40.0], [0.999, 60.19, 10.0]]
    before, after = _step(shallow, start, [[1.002, 60.255, 40.0], [1.002, 60.255, 10.0]], walk=walk)
    bed = _bed(shallow, after)
    state, _tops, what = keep_below(before, after, shallow, ceiling_of(shallow), bed)
    np.testing.assert_array_equal(what, WALL)
    np.testing.assert_array_equal(state.z, [40.0, 10.0])
    np.testing.assert_allclose(np.c_[state.lon, state.lat], [[0.999, 60.19], [0.999, 60.255]], atol=1e-12)
    here = find_containing_elements(shallow, state.lon, state.lat, state.nearest_node)[0]
    np.testing.assert_array_equal(bed.end_elem, here)


@pytest.mark.parametrize("walk", [False, True], ids=["local", "walk"])
def test_a_kick_that_the_ice_takes_back_leaves_the_column(mesh, walk):
    """From 40 m over a bed of 400 m a horizontal kick leads into the ice, where the bed lies at 100 m, and
    is refused.  The vertical kicks after it, 60 m, are those of the column of the start: some of 200
    particles come below 100 m.

    Mutant: the element of the refused end left in the rule (all fold at 100 m)."""
    from kelp.engine.ceiling import refuse_kicks
    from kelp.numerics.diffusion import DiffusionStepArgs
    from kelp.numerics.integrators import _apply_split_az_kick
    sea = _with_bed(mesh, lambda x, y: np.where(x > 1.0, 100.0, 400.0))
    n = 200
    before, after = _step(sea, np.tile([0.999, 60.19, 40.0], (n, 1)), np.tile([1.002, 60.255, 40.0], (n, 1)),
                          walk=walk)
    before = before.replace(nearest_node=find_nearest_nodes(sea, before.lon, before.lat))
    bed = _bed(sea, after)
    bed.end_elem[:] = find_containing_elements(sea, after.lon, after.lat, after.nearest_node)[0]
    state, tops, refused = refuse_kicks(before, after, sea, ceiling_of(sea), np.zeros(n), bed)
    assert refused.all()
    args = DiffusionStepArgs(scheme="uniform", composition="split", kh_x=0.0, kh_y=0.0, seed=3, real_id=0, step_i=0,
                             az_enabled=True, az_const=1.0)
    vel = SimpleNamespace(u=np.zeros((1, 1)), w=np.zeros((1, 1)), az=None)
    z = [_apply_split_az_kick(before, state, sea, 1800.0, args, vel, tops=tops, bed=b).z
         for b in (bed, _bed(sea, before))]
    np.testing.assert_array_equal(*z)
    assert z[0].max() > 110.0


@pytest.mark.parametrize("scheme", ["uniform", "hastings1970"])
def test_no_kick_beside_the_ice_leads_into_the_ground(tmp_path, scheme):
    """The same front, and a bed of 60 m under the open sea west of 0.8 E, with random kicks in all three
    directions: no record lies in the ice or below the bed of its element.

    Old source: every node is 400 m deep, so nothing stops there.  Mutants: the horizontal or the
    vertical kick beside the ice without the rule of the bed."""
    c = cavity.build(tmp_path, FRONT)
    x = cavity._grid()[0][cavity._grid()[2]].mean(axis=1)
    level = np.where(x < 0.8, np.searchsorted(cavity.LEVELS, 60.0), cavity.N_LAYERS)
    ds = xr.load_dataset(c.shelf.mesh)
    ds["nlevels"] = (ds["nlevels"].dims, (level + 1).astype("int32"))
    ds["zbar_e_bottom"] = (ds["zbar_e_bottom"].dims, -cavity.LEVELS[level])
    ds.to_netcdf(c.shelf.mesh)
    n = 200
    seeds = np.c_[np.linspace(0.7, 0.999, n), np.linspace(60.1, 60.3, n), np.linspace(20.0, 59.0, n)]
    walk = {"enabled": True, "scheme": scheme, "seed": 3, "kh_zonal": 500.0, "kh_meridional": 500.0,
            "az_enabled": True, "az_const": 2e-2}
    t, text = _run(c, tmp_path / "r", seeds, 30, numerics={"diffusion": walk})
    _below(t, c)
    low = t.z > np.where(t.lon < 0.8 + 1e-9, 60.0, 400.0)
    assert not low[np.isfinite(t.z)].any(), t.z[low].max()
    assert t.z[t.lon > 0.8].max() > 100.0 and "stopped at its face" in _ice_line(text)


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

    Mutant: the kicks that end in the ice not refused, or followed below a step of one layer (the
    step at 1.3 E)."""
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


def _corner(folder):
    """Ice of 100 m east of 1 E and north of 60.2 N, water at rest."""
    y = cavity._grid()[1][cavity._grid()[2]].mean(axis=1)
    return cavity.build(folder, lambda x: np.where((x > 1.0) & (y > 60.2), 100.0, 0.0))


def test_still_water_beside_a_corner_of_the_ice_stays_even(tmp_path):
    """One step of a random walk of 3 km (east) and 2.5 km (north): the water south-west of the corner
    keeps its particles, 5000 in 0.05 by 0.025 degrees.

    Old source: a kick into the ice kept its part along the first face on its way, round the corner
    or on along the other side, and 11 % of the particles were gone (-6 sigma)."""
    rng = np.random.default_rng(42)
    n = 296000
    seeds = np.c_[rng.uniform(0.76, 1.22, n), rng.uniform(60.095, 60.285, n), np.full(n, 40.0)]
    seeds = seeds[(seeds[:, 0] < 1.0) | (seeds[:, 1] < 60.2)]
    walk = {"enabled": True, "scheme": "uniform", "seed": 200, "kh_zonal": 1300.0,
            "kh_meridional": 850.0}
    cfg = {"dt": 3600.0, "n_steps": 1, "numerics": {"integrator": "euler", "diffusion": walk}}
    ran = case.kelp("run", case.config(_corner(tmp_path).shelf, tmp_path / "r", seeds, **cfg))
    assert ran.code == 0, ran.err
    with xr.open_dataset(tmp_path / "r" / "tracks.nc", decode_times=False) as ds:
        end = np.c_[ds.lon.values[:, -1], ds.lat.values[:, -1]]
    for x0, x1, y0, y1 in ((0.95, 1.0, 60.175, 60.2), (0.975, 1.0, 60.2, 60.225),
                           (1.0, 1.05, 60.1875, 60.2)):
        was, now = (((p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1))
                    for p in (seeds, end))
        came, went = np.count_nonzero(now & ~was), np.count_nonzero(was & ~now)
        assert abs(came - went) < 3.0 * np.sqrt(came + went), (x0, y0, was.sum(), now.sum())


@pytest.mark.parametrize("integrator", ["rk2", "euler"])
def test_a_refused_kick_leaves_the_way_of_the_current(tmp_path, integrator):
    """A current of 0.05 m/s along the front and 0.01 m/s towards it, with kicks across the front only
    (170 m): refused or not, every particle goes the way of the current along the front, 8640 m, and
    keeps its depth.  At the front the kicks go on, so none stays on one meridian.

    Mutants: a refused particle back at the start of the step; the kick made from the start of the
    step."""
    c = cavity.build(tmp_path, FRONT, u=0.01, v=0.05)
    n = 40
    seeds = np.c_[np.linspace(0.96, 0.999, n), np.full(n, 60.13), np.linspace(5.0, 45.0, n)]
    walk = {"enabled": True, "scheme": "uniform", "seed": 3, "kh_zonal": 8.0, "kh_meridional": 0.0}
    t, text = _run(c, tmp_path / "r", seeds, 97, numerics={"integrator": integrator,
                                                           "diffusion": walk})
    _below(t, c)
    # the metric drift of unequal diffusivities to the north, K tan(lat) / R
    way = (0.05 + 8.0 * np.tan(np.radians(60.17)) / 6367500.0) * 96 * 1800.0
    np.testing.assert_allclose((t.lat[:, -1] - t.lat[:, 0]) * M, way, atol=3.0)
    np.testing.assert_allclose(t.z, np.repeat(seeds[:, 2:], t.z.shape[1], axis=1), rtol=0, atol=1e-6)
    assert (t.lon <= 1.0).all() and (t.lon[:, -1] < 0.995).sum() > 5
    assert " particles stopped at its face (" in _ice_line(text)


def test_a_refused_kick_changes_no_vertical_one(tmp_path):
    """Still water, 300 particles at 40 m beside the front, mixing of 1e-3 m2/s: with the horizontal
    kicks, many of them refused, every depth is that of the run with the vertical ones alone.

    Mutant: no vertical kick where the horizontal one is refused."""
    c = cavity.build(tmp_path, FRONT)
    seeds = np.c_[np.linspace(0.98, 0.999, 300), np.full(300, LAT), np.full(300, 40.0)]
    got = {}
    for kh in (0.0, 50.0):
        walk = {"enabled": True, "scheme": "uniform", "seed": 3, "kh_zonal": kh, "kh_meridional": kh,
                "az_enabled": True, "az_const": 1e-3}
        got[kh], text = _run(c, tmp_path / f"r{kh}", seeds, 40, numerics={"diffusion": walk})
    assert "stopped at its face" in _ice_line(text)
    assert got[0.0].z.max() < 100.0 and np.ptp(got[0.0].z[:, -1]) > 20.0
    np.testing.assert_array_equal(got[50.0].z, got[0.0].z)


# ---------------------------------------------------------------------------
# where mode.max_levels keeps no water below the ice
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kick", [False, True])
def test_no_way_below_ice_without_a_kept_layer(tmp_path, kick):
    """``mode.max_levels: 6`` ends the run's water at 100 m, the base of the ice from 1 E on: a particle
    at 100 m stops at the front as one at 99 m does, with the current and in a random walk, and goes on
    along it.

    Old source: it goes under the ice at 100 m and is mixed down to 100.5 m."""
    c = cavity.build(tmp_path, FRONT, u=0.1, v=0.02)
    walk = {"enabled": True, "scheme": "uniform", "seed": 3, "kh_zonal": 20.0 * kick,
            "kh_meridional": 0.0, "az_enabled": True, "az_const": 1e-3 * kick}
    seeds = [[0.98, 60.13, 100.0], [0.98, 60.13, 99.0], [1.02, 60.13, 100.0]]
    t, text = _run(c, tmp_path / "r", seeds, 40, mode={"max_levels": 6},
                   numerics={"diffusion": walk})
    np.testing.assert_array_equal(t.status[:, -1], [S.ALIVE, S.ALIVE, S.OUTSIDE])
    assert (t.lon[:2] <= 1.0).all() and (t.lat[:2, -1] > 60.135).all()
    assert "2 particles stopped at its face" in _ice_line(text)


# ---------------------------------------------------------------------------
# on an edge or a node of the front
# ---------------------------------------------------------------------------

def _renumbered(c, folder):
    """The same mesh with its elements in the opposite order."""
    from tests._fesom2_synth import write_meshdiag
    x, y, tri = cavity._grid()
    level = [np.abs(cavity.LEVELS[:, None] - top[None, :]).argmin(axis=0) + 1
             for top in (c.top, c.node_top)]
    n, e, last = x.size, len(tri), cavity.LEVELS.size
    path = write_meshdiag(
        folder / "other.nc", "comp", geometry=(x, y, (tri[::-1] + 1).astype("int32")),
        zbar=-cavity.LEVELS, zbar_n_bottom=np.full(n, -400.0), nlevels=np.full(e, last),
        ulevels=level[0][::-1], zbar_e_bottom=np.full(e, -400.0), nlevels_nod2D=np.full(n, last),
        ulevels_nod2D=level[1])
    return c._replace(shelf=c.shelf._replace(mesh=path))


@pytest.mark.parametrize("rotation", [None, "fesom2"], ids=["geographic", "turned"])
def test_a_seed_on_the_front_stays_where_it_is(tmp_path, rotation):
    """At 40 m on two nodes and in the middle of two edges of the front, water at rest: whatever the order
    of the elements and the search, the depth is kept in every record and no seed counts as one in the
    ice.  A seed on an edge between two bases gets the higher one.

    Old source: with one of the two orders put on the base at 100 m."""
    c = cavity.build(tmp_path, lambda x: np.where(x > 1.5, 150.0, np.where(x > 1.0, 100.0, 0.0)))
    seeds = [[1.0, lat, 40.0] for lat in (60.1, 60.2, 60.15, 60.25)] + [[1.5, 60.2, 40.0], [1.5, LAT, 40.0]]
    want = np.array([40.0] * 4 + [100.0] * 2)
    more = {"mesh": {"rotation": rotation}} if rotation else {}
    for name, this in (("one", c), ("other", _renumbered(c, tmp_path))):
        for search in ("local", "walk"):
            folder = tmp_path / f"{name}_{search}"
            t, text = _run(this, folder, seeds, 6, numerics={"elem_search": search}, **more)
            np.testing.assert_array_equal(t.z, np.repeat(want[:, None], t.z.shape[1], axis=1))
            assert (t.status == S.ALIVE).all()
            told = case.kelp("info", folder / "run.yaml").out
            for out in (text, told):
                assert "2 inside the ice, put on its base" in case.line(out, "Seeds:")
            assert _ice_line(text) == "ice shelf: 2 seeds inside the ice were put on its base"


def test_from_the_front_into_the_ice(tmp_path):
    """Released on a node and on an edge of the front, with a current of 0.1 m/s into the ice and
    0.02 m/s along it, seven hours: the particles go along the front and no farther, in both orders of
    the elements; 60.2 N, a line of the mesh that they cross, does not stop them.

    Old source: put on the base at their release and gone below the ice."""
    c = cavity.build(tmp_path, FRONT, u=0.1, v=0.02)
    seeds = [[1.0, 60.1, 40.0], [1.0, 60.199, 40.0]]
    for name, this in (("one", c), ("other", _renumbered(c, tmp_path))):
        t, _text = _run(this, tmp_path / name, seeds, 15)
        np.testing.assert_array_equal(t.z, 40.0)
        np.testing.assert_allclose(t.lon, 1.0, rtol=0, atol=1e-9)
        np.testing.assert_allclose((t.lat[:, -1] - t.lat[:, 0]) * M, 0.02 * 14 * 1800.0, atol=1.0)
