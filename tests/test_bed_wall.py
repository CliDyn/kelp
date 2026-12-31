"""A step of the bed is a wall for a particle of a 3-D run on z-levels (``kelp.engine.bed``): the rule
on one state, and the ways along the wall (``kelp.engine.coast.along_the_ice``, ``along_the_pixels``).

The state after the flow is made by hand: the depth is the one that the flow gave, not held at any bed,
and the room of the rule holds the elements of the ends.  The cells of the mesh are 0.1 degree wide, each
cut by the diagonal from its south-east to its north-west corner.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.core.mesh import (build_elem_neighbors, find_containing_elements, find_nearest_nodes,
                            set_exact_nearest)
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import make_state
from tests._bed_case import LEVELS, stair

M = 111120.0
THREE_D = SimpleNamespace(Fdrift3D=True)
#: from 60 to 20 m at 0.2 E
STEP = [60.0, 60.0, 20.0, 20.0]
WALKS = pytest.mark.parametrize("walk", [False, True], ids=["local", "walk"])


def on(bed):
    """The depth of a particle on a bed."""
    return np.nextafter(bed, 0.0)


def shaped(bed_of, *, walk=False, lat0=0.0, columns=4, rows=4):
    """A mesh whose elements have the bed ``bed_of(lon, lat)`` of their centres, 100 m at most."""
    s = stair(np.full((rows, columns), 100.0), layout="node", walk=walk, lat0=lat0)
    s.mesh.metadata["elem_bed"] = np.asarray(
        bed_of(s.mesh.elem_center_lon, s.mesh.elem_center_lat), dtype=np.float64)
    return s


def find(mesh, lon, lat):
    """``(node, element)`` of points."""
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    node = find_nearest_nodes(mesh, lon, lat)
    return node, find_containing_elements(mesh, lon, lat, node)[0]


def keep(mesh, start, end, *, walk=False, status=S.ALIVE, elem=None, skip=None):
    """The rule after a flow from ``start`` to ``end`` (rows lon, lat, z).  As in the step of release,
    the state before knows no nearest node.  ``elem``: the elements in the room, else those found."""
    from kelp.engine.bed import bed_rule_of
    start, end = (np.atleast_2d(np.asarray(a, dtype=np.float64)) for a in (start, end))
    n = len(start)
    before = make_state(*start.T).replace(status=np.full(n, status, np.int32))
    node, found = find(mesh, end[:, 0], end[:, 1])
    if elem is not None:
        found = np.asarray(elem, dtype=np.int32)
    after = before.replace(lon=end[:, 0].copy(), lat=end[:, 1].copy(), z=end[:, 2].copy(),
                           nearest_node=node)
    if walk:
        before = before.replace(elem=find(mesh, start[:, 0], start[:, 1])[1])
        after = after.replace(elem=found.copy())
    names = ("lon", "lat", "z", "status", "nearest_node") + ("elem",) * walk
    given = {k: getattr(after, k).copy() for k in names}
    rule = bed_rule_of(mesh, THREE_D, n)
    room = rule.room(n)
    assert room.dtype == np.int32 and (room == -1).all()
    room[:] = found
    state = (rule if skip is None else rule.without(np.asarray(skip))).keep(before, after)
    for k, a in given.items():
        np.testing.assert_array_equal(getattr(after, k), a)     # the state given is not written to
    return SimpleNamespace(before=before, after=after, state=state, rule=rule,
                           place=np.c_[state.lon, state.lat, state.z])


def at_home(got, mesh, walk=False):
    """Node and elements are those of the place, except on an edge."""
    node, elem = find(mesh, got.state.lon, got.state.lat)
    np.testing.assert_array_equal(got.state.nearest_node, node)
    np.testing.assert_array_equal(got.rule.end_elem, elem)
    if walk:
        np.testing.assert_array_equal(got.state.elem, elem)
        assert got.state.elem.dtype == np.int32


# ---------------------------------------------------------------------------
# along the wall, back to the start
# ---------------------------------------------------------------------------

@WALKS
def test_the_part_along_the_wall_is_kept(walk):
    """30 m deep into the step from 60 to 20 m, slanting: the particle keeps its longitude and gets the
    latitude, the depth, the node and the element of its new place.

    Mutants: back at the start; lifted onto 20 m; the element of the end left in the room."""
    mesh = stair(STEP, layout="node").mesh
    got = keep(mesh, [0.199, 0.16, 30.0], [0.202, 0.225, 31.0], walk=walk)
    assert got.place[0, 0] == 0.199 and got.place[0, 2] == 31.0
    assert got.place[0, 1] == pytest.approx(0.225, abs=1e-12)
    assert find(mesh, [0.199], [0.16])[1][0] != got.rule.end_elem[0]
    at_home(got, mesh, walk)
    np.testing.assert_array_equal(got.rule.steps, [1, 0, 0])
    np.testing.assert_array_equal(got.rule.ever, [[True], [False]])


def test_along_a_slanting_wall_in_metres():
    """The bed is shallow north-east of the diagonal from (0.2, 60.1) to (0.1, 60.2).  In metres the
    diagonal is 5540 m by 11112 m: a step of 300 m to the east goes 300 cos(a) m along it to the
    south-east, with ``tan a`` the ratio of the two.

    Mutant: the plane of degrees, without cos(lat)."""
    mesh = shaped(lambda x, y: np.where(x + y > 60.3, 20.0, 100.0), lat0=60.0).mesh
    c = np.cos(np.radians(60.15))
    got = keep(mesh, [0.149, 60.15, 30.0], [0.149 + 300.0 / (M * c), 60.15, 30.0])
    a = np.arctan2(1.0, c)
    way = 300.0 * np.cos(a)
    assert (got.place[0, 0] - 0.149) * M * c == pytest.approx(way * np.cos(a), abs=1e-6)
    assert (got.place[0, 1] - 60.15) * M == pytest.approx(-way * np.sin(a), abs=1e-6)
    np.testing.assert_array_equal(got.rule.steps, [1, 0, 0])


@WALKS
def test_in_a_corner_it_stays_where_the_step_began(walk):
    """Shallow east of 0.2 E and north of 0.2 N.  Node and element are those of the start, both others
    than those of the end.

    Mutant: node or element of the end kept."""
    mesh = shaped(lambda x, y: np.where((x > 0.2) | (y > 0.2), 20.0, 100.0)).mesh
    got = keep(mesh, [0.149, 0.16, 30.0], [0.202, 0.203, 33.0], walk=walk)
    np.testing.assert_array_equal(got.place, [[0.149, 0.16, 33.0]])
    assert got.state.nearest_node[0] != got.after.nearest_node[0]
    at_home(got, mesh, walk)
    np.testing.assert_array_equal(got.rule.steps, [0, 1, 0])
    np.testing.assert_array_equal(got.rule.ever, [[True], [False]])


def test_the_first_closed_edge_on_the_line_counts():
    """Beds of 100, 60 and 20 m with steps at 0.2 E and at the diagonal of the next cell, 50 m deep:
    the first step is none for the particle, the wall is the diagonal.

    Mutants: the first shallower element; the edge of the last element on the line."""
    mesh = shaped(lambda x, y: np.where(x < 0.2, 100.0, np.where(x + y < 0.4, 60.0, 20.0))).mesh
    c = np.cos(np.radians(0.12))
    got = keep(mesh, [0.19, 0.12, 50.0], [0.33, 0.12, 50.0])
    along = 0.14 * c * c / (1.0 + c * c)             # the diagonal is c by -1
    np.testing.assert_allclose(got.place, [[0.19 + along, 0.12 - along, 50.0]], rtol=0, atol=1e-12)


def test_a_shallow_patch_across_the_way_along():
    """Along the wall at 0.2 E the way leads through one shallow cell, its end is deep again: the
    particle does not pass through the patch.

    Mutant: only the end looked at."""
    mesh = shaped(lambda x, y: np.where(
        (x > 0.2) | ((x > 0.1) & (y > 0.1) & (y < 0.2)), 20.0, 100.0)).mesh
    start, end = [0.1999, 0.09, 30.0], [0.21, 0.21, 30.0]
    assert mesh.metadata["elem_bed"][find(mesh, [start[0]], [end[1]])[1][0]] == 100.0
    got = keep(mesh, start, end)
    np.testing.assert_array_equal(got.place, [start])
    np.testing.assert_array_equal(got.rule.steps, [0, 1, 0])


def test_a_second_wall_behind_the_first():
    """The wall runs along 0.2 E and from 0.2 N on along the diagonal to the north-west.  The way
    along the first part meets the second: the particle takes the part of its whole way along that,
    half the difference of the way to the north and to the east.

    Mutants: no second wall (back at the start); the way along the first one laid along the second."""
    mesh = shaped(lambda x, y: np.where((x > 0.2) | (x + y > 0.4), 20.0, 100.0)).mesh
    got = keep(mesh, [0.1995, 0.19, 30.0], [0.2095, 0.22, 30.0])
    np.testing.assert_allclose(got.place, [[0.1995 - 0.01, 0.19 + 0.01, 30.0]], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(got.rule.steps, [1, 0, 0])
    # into the corner between the two: each sends it into the other
    got = keep(mesh, [0.1995, 0.19, 30.0], [0.2295, 0.20, 30.0])
    np.testing.assert_allclose(got.place, [[0.1995, 0.20, 30.0]], rtol=0, atol=1e-12)
    got = keep(mesh, [0.1995, 0.1995, 30.0], [0.2295, 0.2095, 30.0])
    np.testing.assert_array_equal(got.place, [[0.1995, 0.1995, 30.0]])
    np.testing.assert_array_equal(got.rule.steps, [0, 1, 0])


def drift(mesh, lon, lat, d, steps, *, walk=False):
    """A steady flow of ``d`` degrees a step at 30 m: the way of each particle in the second half of
    the steps, degrees, and the last states and rule.  None is lifted, none lies below its bed."""
    from kelp.engine.bed import bed_rule_of
    from kelp.numerics.bed import beds_at
    n = lon.size
    node, elem = find(mesh, lon, lat)
    state = make_state(lon, lat, np.full(n, 30.0)).replace(nearest_node=node, elem=elem if walk else None)
    rule = bed_rule_of(mesh, THREE_D, n)
    for step in range(steps):
        if step == steps // 2:
            half = state
        lon, lat = state.lon + d[0], state.lat + d[1]
        node, elem = find(mesh, lon, lat)
        assert (elem >= 0).all()
        rule.room(n)[:] = elem
        flow = state.replace(lon=lon, lat=lat, nearest_node=node, elem=elem if walk else None)
        before, state = state, rule.keep(state, flow)
        assert (state.z == 30.0).all()
        beds = beds_at(mesh, rule.bed, state.lon, state.lat, state.nearest_node, np.ones(n, dtype=bool))[0]
        assert (beds >= 30.0).all()
    return np.c_[state.lon - half.lon, state.lat - half.lat], before, state, rule


def zigzag(walk=False):
    """A step that runs to the north-north-west, along a meridian in one row of cells and along the
    diagonal of a cell in the next."""
    def bed_of(x, y):
        row = np.floor(y / 0.1)
        edge = 2.0 - 0.1 * np.floor(row / 2)
        there = np.where(row % 2 == 1, x + y > edge + 0.1 * row, x > edge)
        return np.where(there, 20.0, 100.0)
    return shaped(bed_of, walk=walk, rows=30, columns=24).mesh


@WALKS
@pytest.mark.parametrize("angle, part", [(20, 0.8), (45, 0.7), (60, 0.5), (70, 0.05)])
def test_a_zigzag_of_edges_holds_nothing(angle, part, walk):
    """A steady flow at these angles to the wall: no particle stands still, and all together go along the
    wall at least that part of the flow's way along it.

    Mutant: no second wall; at 45 degrees 44 % stand in the bends."""
    along = np.array([-0.1, 0.2]) / np.hypot(0.1, 0.2)
    course = np.arctan2(0.2, -0.1) - np.radians(angle)
    d = 0.004 * np.array([np.cos(course), np.sin(course)])
    rng = np.random.default_rng(1)
    lat = rng.uniform(0.3, 1.0, 200)
    lon = 2.0 - lat / 2.0 - rng.uniform(0.1, 0.2, 200)
    way, _before, state, rule = drift(zigzag(walk), lon, lat, d, 300, walk=walk)
    assert rule.ever[0].all()
    assert (np.hypot(*way.T) > 1e-6).all(), np.mean(np.hypot(*way.T) <= 1e-6)
    assert (way @ along).mean() > part * 150 * (d @ along)


# ---------------------------------------------------------------------------
# the depth at the wall
# ---------------------------------------------------------------------------

def test_its_own_bed_first():
    """A grain sinks from 19 to 25 m over a bed of 20 m.  Into the next element with 20 m: on the bed
    there, no wall.  Into one with 18 m: a wall that it meets at 20 m.

    Mutant: the wall judged by the depth of the flow, 25 m."""
    for bed, place, steps in ((20.0, [0.202, 0.17, on(20.0)], [0, 0, 1]),
                              (18.0, [0.199, 0.17, on(20.0)], [1, 0, 0])):
        mesh = shaped(lambda x, y: np.where(x > 0.2, bed, 20.0)).mesh
        got = keep(mesh, [0.199, 0.17, 19.0], [0.202, 0.17, 25.0])
        np.testing.assert_allclose(got.place, [place], rtol=0, atol=1e-15)
        assert got.place[0, 2] == place[2]
        np.testing.assert_array_equal(got.rule.steps, steps)
        np.testing.assert_array_equal(got.rule.ever[:, 0], [bed == 18.0, bed == 20.0])


def test_a_step_of_a_millimetre_is_a_wall():
    """For the particle below its upper edge, not for the one above.  Mutant: a tolerance of 1 mm."""
    mesh = shaped(lambda x, y: np.where(x > 0.2, 49.999, 50.0)).mesh
    got = keep(mesh, [[0.199, 0.17, 49.9995], [0.199, 0.17, 49.998]],
               [[0.202, 0.17, 49.9995], [0.202, 0.17, 49.998]])
    np.testing.assert_array_equal(got.place[:, 0], [0.199, 0.202])
    np.testing.assert_array_equal(got.place[:, 2], [49.9995, 49.998])


def test_equal_beds_are_none():
    """On the bed over flat ground from element to element.

    Mutants: closed from ``bed >= depth`` on; the elements of the state copied without need."""
    mesh = stair([20.0] * 4, layout="node").mesh
    got = keep(mesh, [0.199, 0.17, on(20.0)], [0.202, 0.21, on(20.0)], walk=True)
    assert got.state is got.after and not got.rule.steps.any()


def test_off_the_shelf_it_keeps_its_depth():
    """From 20 m out over 60 m, on the bed and sinking.  Mutant: held by the bed of the start."""
    mesh = stair(STEP, layout="node").mesh
    got = keep(mesh, [[0.202, 0.17, on(20.0)], [0.202, 0.17, 19.0]],
               [[0.199, 0.17, on(20.0)], [0.199, 0.17, 25.0]])
    assert got.state is got.after


def test_a_seed_below_its_bed_goes_onto_it():
    """Over 20 m: from 30 m, in its element and into the next.  Into a deeper element nothing holds it.

    Mutant: a wall wherever the bed of the end lies above the depth of the start."""
    mesh = stair(STEP, layout="node").mesh
    got = keep(mesh, [[0.25, 0.17, 30.0], [0.299, 0.17, 30.0], [0.202, 0.17, 30.0]],
               [[0.251, 0.17, 30.0], [0.302, 0.17, 30.0], [0.199, 0.17, 30.0]])
    np.testing.assert_array_equal(
        got.place, [[0.251, 0.17, on(20.0)], [0.302, 0.17, on(20.0)], [0.199, 0.17, 30.0]])
    at_home(got, mesh)
    np.testing.assert_array_equal(got.rule.steps, [0, 0, 2])


# ---------------------------------------------------------------------------
# on an edge
# ---------------------------------------------------------------------------

@WALKS
def test_the_deeper_element_of_an_edge(walk):
    """At rest on the edge between 60 and 20 m, at the shallower bed and below it: the particle keeps
    its depth whichever element the search gave, and the deeper one is written down.

    Mutants: asked only below the bed of the element found; the element left in the room."""
    mesh = stair(STEP, layout="node").mesh
    shallow, deep = (find(mesh, [x], [0.17])[1][0] for x in (0.2001, 0.1999))
    for z in (on(20.0), 30.0):
        for elem in (shallow, deep):
            got = keep(mesh, [0.2, 0.17, z], [0.2, 0.17, z], elem=[elem], walk=walk)
            np.testing.assert_array_equal(got.place, [[0.2, 0.17, z]])
            assert got.rule.end_elem[0] == deep and not got.rule.steps.any()
            if walk:
                assert got.state.elem[0] == deep
            assert (got.state is got.after) == (elem == deep or not walk)


def test_a_start_on_an_edge_counts_as_deep():
    """From the edge into the shallow cell: a wall, at the depth of the particle.

    Mutant: the bed of the element that the search finds at the start (20 m: lifted)."""
    from kelp.numerics.bed import bed_of
    mesh = stair(STEP[::-1], layout="node").mesh              # the shallow one is found first
    assert bed_of(mesh).depth[find(mesh, [0.2], [0.17])[1][0]] == on(20.0)
    got = keep(mesh, [0.2, 0.17, 30.0], [0.197, 0.18, 30.0])
    np.testing.assert_allclose(got.place, [[0.2, 0.18, 30.0]], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(got.rule.steps, [1, 0, 0])


@pytest.mark.parametrize("beside", [0.0, 5e-8, -1e-15], ids=["on it", "behind it", "before it"])
@pytest.mark.parametrize("wall", ["meridian", "diagonal"])
def test_on_the_wall_itself_it_goes_on_along_it(wall, beside):
    """From a place on the edge, or some millimetres behind it where the search still finds the deep
    element: twenty steps go along the wall, over the edges that follow each other in it.

    Mutant: the wall just met looked at again on the way along it, which holds the particle for ever."""
    if wall == "meridian":
        mesh = shaped(lambda x, y: np.where(x > 0.2, 20.0, 100.0), rows=8).mesh
        place, d, way = [0.2 + beside, 0.05, 30.0], np.array([3e-3, 0.03]), [0.0, 0.03]
    else:
        mesh = shaped(lambda x, y: np.where(x + y > 0.8, 20.0, 100.0), rows=8, columns=8).mesh
        place, d, way = [0.75 + beside, 0.05, 30.0], np.array([-0.02, 0.03]), [-0.025, 0.025]
    start = np.array(place)
    for _ in range(20):
        got = keep(mesh, place, [place[0] + d[0], place[1] + d[1], 30.0])
        np.testing.assert_array_equal(got.rule.steps, [1, 0, 0])
        place = got.place[0]
    np.testing.assert_allclose(place[:2] - start[:2], 20 * np.array(way), rtol=0, atol=1e-5)


# ---------------------------------------------------------------------------
# land
# ---------------------------------------------------------------------------

def _land_along(mesh, lon):
    """Closed edges along a meridian, as beside an island one edge wide."""
    behind = build_elem_neighbors(mesh).copy()
    west = mesh.elem_center_lon < lon
    behind[(behind >= 0) & (west[behind] != west[:, None])] = -1
    mesh._elem_neighbors = behind


def test_land_before_the_step_and_behind_it():
    """The same two ends, 30 m deep into 20 m.  The step at 0.2 E and land at 0.3 E: a wall.  Land at
    0.2 E and the step at 0.3 E: no wall, the particle stands on the bed at the end of its way, and
    the rule of the coast judges that way.

    Mutants: land taken for a wall without a way along; the bed not held."""
    way = [0.15, 0.17, 30.0], [0.35, 0.19, 30.0]
    mesh = stair(STEP, layout="node").mesh
    _land_along(mesh, 0.3)
    got = keep(mesh, *way)
    np.testing.assert_allclose(got.place, [[0.15, 0.19, 30.0]], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(got.rule.steps, [1, 0, 0])
    mesh = stair([60.0, 60.0, 60.0, 20.0], layout="node").mesh
    _land_along(mesh, 0.2)
    got = keep(mesh, *way)
    np.testing.assert_array_equal(got.place, [[0.35, 0.19, on(20.0)]])
    at_home(got, mesh)
    np.testing.assert_array_equal(got.rule.steps, [0, 0, 1])
    np.testing.assert_array_equal(got.rule.ever, [[False], [True]])


def test_the_way_along_leads_over_no_land():
    """Closed edges along 0.2 N, water at the end of the way along: back to the start.

    Mutant: the way along the wall not followed from element to element."""
    mesh = stair(STEP, layout="node").mesh
    behind = build_elem_neighbors(mesh).copy()
    south = mesh.elem_center_lat < 0.2
    behind[(behind >= 0) & (south[behind] != south[:, None])] = -1
    mesh._elem_neighbors = behind
    got = keep(mesh, [0.1999, 0.17, 30.0], [0.21, 0.23, 30.0])
    np.testing.assert_array_equal(got.place, [[0.1999, 0.17, 30.0]])
    np.testing.assert_array_equal(got.rule.steps, [0, 1, 0])


def test_what_the_way_along_met():
    """The three answers of ``along_the_ice``, and the depth at which the way along is looked at.

    Mutants: that depth not used; a way through too many elements, or a start in no element, called
    land."""
    from kelp.engine.coast import LAND_FIRST, NO_WAY, SLID, along_the_ice, water_neighbors
    assert (SLID, NO_WAY, LAND_FIRST) == (1, 0, -1)

    def ask(mesh, start, end, through=np.inf, elem=None):
        place = [np.array([v]) for v in (*start, *end)]
        elem = find(mesh, *place[:2])[1] if elem is None else np.array([elem])
        lon, lat, found = along_the_ice(
            *place, elem, np.array([-30.0]), -mesh.metadata["elem_bed"], mesh.elem_nodes,
            mesh.nodes_lon, mesh.nodes_lat, water_neighbors(mesh), np.array([through]))
        assert found.dtype == np.int8
        assert found[0] == SLID or (lon[0], lat[0]) == tuple(start)
        return found[0]

    patch = shaped(lambda x, y: np.where(
        (x > 0.2) | ((x > 0.1) & (y > 0.1) & (y < 0.2)), 20.0, 100.0)).mesh
    way = (0.1999, 0.09), (0.21, 0.21)
    assert ask(patch, *way) == SLID
    assert ask(patch, *way, through=-30.0) == NO_WAY
    assert ask(patch, *way, elem=-1) == NO_WAY
    assert ask(patch, (0.05, 0.05), (0.06, 0.05)) == NO_WAY           # nothing in the way
    assert ask(patch, (0.05, 0.05), (-0.06, 0.05)) == LAND_FIRST      # the edge of the mesh
    long = shaped(lambda x, y: np.where(x > 15.0, 20.0, 100.0), rows=1, columns=160).mesh
    assert ask(long, (10.03, 0.05), (15.03, 0.05)) == SLID
    assert ask(long, (0.03, 0.05), (15.03, 0.05)) == NO_WAY


# ---------------------------------------------------------------------------
# which particles
# ---------------------------------------------------------------------------

def test_failed_floating_settled_beached_untouched():
    """Only ``ALIVE`` ones are held.  A floating one is shown to the step as ``ALIVE`` and named to
    :meth:`without`, whose view counts into the same arrays.

    Mutants: the status not asked; the mask not asked; counters of its own."""
    mesh = stair(STEP, layout="node").mesh
    codes = np.array([int(s) for s in S], np.int32)
    n = codes.size
    way = np.tile([0.199, 0.17, 30.0], (n, 1)), np.tile([0.202, 0.17, 30.0], (n, 1))
    got = keep(mesh, *way, status=codes)
    alive = codes == S.ALIVE
    np.testing.assert_array_equal(got.place[:, 0], np.where(alive, 0.199, 0.202))
    np.testing.assert_array_equal(got.place[:, 2], 30.0)
    np.testing.assert_array_equal(got.state.status, codes)
    skip = np.arange(n) % 2 == 0
    got = keep(mesh, *way, skip=skip)
    np.testing.assert_array_equal(got.place[:, 0], np.where(skip, 0.202, 0.199))
    np.testing.assert_array_equal(got.rule.ever[0], ~skip)
    assert got.rule.steps[0] == np.count_nonzero(~skip)
    assert keep(mesh, *way, skip=np.ones(n, dtype=bool)).rule.steps.sum() == 0


@WALKS
def test_a_particle_without_an_element_is_looked_for(walk):
    """A velocity lock has held it: no element in the room.  Below its bed it goes onto it, above it
    nothing changes; both have their element afterwards.

    Mutant: passed over without an element."""
    mesh = stair(STEP, layout="node").mesh
    way = [[0.25, 0.17, 30.0], [0.15, 0.17, 30.0]]
    got = keep(mesh, way, way, elem=[-1, -1], walk=walk)
    np.testing.assert_array_equal(got.place[:, 2], [on(20.0), 30.0])
    at_home(got, mesh, walk)


def test_nothing_met_same_object():
    """Mutant: the arrays copied in every step."""
    mesh = stair(STEP, layout="node").mesh
    got = keep(mesh, [[0.199, 0.17, 19.0], [0.15, 0.17, 59.0]], [[0.202, 0.17, 19.0], [0.16, 0.17, 59.5]],
               walk=True)
    assert got.state is got.after and not got.rule.steps.any() and not got.rule.ever.any()


def test_many_particles_at_once():
    """The outcomes of single particles do not mix.  Mutant: an index of one selection used in another."""
    mesh = shaped(lambda x, y: np.where((x > 0.2) | (y > 0.3), 20.0, 60.0)).mesh
    start = np.array([[0.199, 0.16, 30.0], [0.15, 0.15, 70.0], [0.15, 0.299, 30.0], [0.199, 0.299, 30.0],
                      [0.25, 0.15, 19.0], [0.1, 0.05, 10.0], [0.25, 0.15, on(20.0)]])
    end = np.array([[0.202, 0.225, 31.0], [0.151, 0.15, 70.0], [0.155, 0.302, 30.0], [0.202, 0.305, 30.0],
                    [0.26, 0.15, 25.0], [0.12, 0.05, 10.0], [0.26, 0.15, on(20.0)]])
    want = np.array([[0.199, 0.225, 31.0], [0.151, 0.15, on(60.0)], [0.155, 0.299, 30.0],
                     [0.199, 0.299, 30.0], [0.26, 0.15, on(20.0)], [0.12, 0.05, 10.0],
                     [0.26, 0.15, on(20.0)]])
    rng = np.random.default_rng(1)
    pick = rng.integers(0, 7, 200)
    got = keep(mesh, start[pick], end[pick], walk=True)
    np.testing.assert_allclose(got.place, want[pick], rtol=0, atol=1e-12)
    at_home(got, mesh, walk=True)
    count = np.bincount(pick, minlength=7)
    np.testing.assert_array_equal(got.rule.steps, [count[0] + count[2], count[3], count[1] + count[4]])
    np.testing.assert_array_equal(got.rule.ever, [np.isin(pick, [0, 2, 3]), np.isin(pick, [1, 4])])


def test_which_runs_have_the_rule():
    """None in 2-D, on sigma layers and on cell sides.  The room is for the particles of the run.

    Mutant: the mode not asked."""
    from kelp.engine.bed import bed_rule_of
    mesh = stair(STEP, layout="node").mesh
    rule = bed_rule_of(mesh, THREE_D, 3)
    assert rule.steps.dtype == np.int64 and rule.steps.shape == (3,)
    assert rule.ever.dtype == bool and rule.ever.shape == (2, 3)
    rule.end_elem[:] = 7
    assert rule.room(3) is rule.end_elem and (rule.end_elem == -1).all()
    with pytest.raises(ValueError, match="3 particles"):
        rule.room(4)
    assert bed_rule_of(mesh, SimpleNamespace(Fdrift3D=False), 3) is None
    mesh.vertical_coord = "sigma"
    assert bed_rule_of(mesh, THREE_D, 3) is None


def test_the_beds_for_the_kicks():
    """With the elements of the room, with others, and where they are not known; infinite outside the
    mask.  On an edge the deeper one, asked for a particle on the shallower bed.

    Mutants: the elements given not used; the depths not handed on."""
    from kelp.engine.bed import bed_rule_of
    mesh = stair(STEP, layout="node").mesh
    state = make_state([0.15, 0.25, 0.25, 0.2], [0.17] * 4, [10.0, 10.0, 10.0, on(20.0)])
    node, elem = find(mesh, state.lon, state.lat)
    state = state.replace(nearest_node=node)
    rule = bed_rule_of(mesh, THREE_D, 4)
    mask = np.array([True, True, False, True])
    want = np.array([on(60.0), on(20.0), np.inf, on(60.0)])
    np.testing.assert_array_equal(rule.beds(state, mask), want)
    rule.end_elem[:] = elem
    rule.end_elem[3] = find(mesh, [0.2001], [0.17])[1][0]
    kept = rule.end_elem.copy()
    np.testing.assert_array_equal(rule.beds(state, mask), want)
    np.testing.assert_array_equal(rule.end_elem, kept)
    np.testing.assert_array_equal(rule.beds(state, mask, elem=elem[[1, 0, 0, 0]])[:2],
                                  [on(20.0), on(60.0)])


# ---------------------------------------------------------------------------
# pixels
# ---------------------------------------------------------------------------

def unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def degrees(p):
    return np.degrees(np.arctan2(p[..., 1], p[..., 0])), np.degrees(np.arctan2(
        p[..., 2], np.hypot(p[..., 0], p[..., 1])))


def pixels(depth_of, nside=16, wet=None):
    """A mesh of pixels with the bed ``depth_of(lon, lat)`` of their centres, and the centres.  The
    nearest node is the exact one, as in a run."""
    hp = pytest.importorskip("healpy")
    from kelp.readers.healpix import build_healpix_dual_mesh
    lon, lat = hp.pix2ang(nside, np.arange(12 * nside ** 2), nest=True, lonlat=True)
    lon = (lon + 180.0) % 360.0 - 180.0
    mesh = build_healpix_dual_mesh(nside, depth=depth_of(lon, lat), z_levels=LEVELS,
                                   wet_mask=None if wet is None else wet(lon, lat))
    set_exact_nearest(mesh, True)
    return mesh, unit(mesh.nodes_lon, mesh.nodes_lat)


def first_closed(mesh, centres, a, b, z, parts=20000):
    """By hand: the nearest pixels of many points on the chord; ``(open pixel, closed pixel, share)`` of
    the first one that is too shallow, or None."""
    way = a + np.linspace(0.0, 1.0, parts + 1)[:, None] * (b - a)
    around = np.flatnonzero(centres @ a > 0.8)
    near = around[(way @ centres[around].T).argmax(axis=1)]
    closed = np.flatnonzero(mesh.depth[near] < z)
    if not closed.size:
        return None
    j = closed[0]
    return near[j - 1], near[j], j / parts


def test_pixels_along_the_line_between_the_centres():
    """80 N, two pixels, 30 m deep into 20 m: the way loses its part along the line that joins the two
    centres.  The place lies as far before the middle between them as the start, the nearest pixel is
    the open one, and the nearest pixel changes at the crossing found.

    Mutants: the edge of the dual element; the plane of longitude and latitude; lifted."""
    mesh, centres = pixels(lambda lon, lat: np.full(lon.size, 60.0))
    a = int(find_nearest_nodes(mesh, np.array([40.0]), np.array([80.0]))[0])
    b = int(np.argsort(centres @ centres[a])[-2])
    mesh.depth[b] = 20.0
    n = (centres[b] - centres[a]) / np.linalg.norm(centres[b] - centres[a])
    side = np.cross(centres[a], n)
    start = 0.55 * centres[a] + 0.45 * centres[b]
    way = 0.02 * n + 0.012 * side
    start, end = (p / np.linalg.norm(p) for p in (start, start + way))
    s, e = degrees(start), degrees(end)
    assert abs(s[1] - 80.0) < 4.0
    got = keep(mesh, [*s, 30.0], [*e, 31.0], walk=True)
    assert got.after.nearest_node[0] == b and got.state.nearest_node[0] == a
    d = end - start
    want = start + d - (d @ n) * n
    want /= np.linalg.norm(want)
    np.testing.assert_allclose(unit(*got.place[0, :2]), want, rtol=0, atol=1e-14)
    assert got.place[0, 2] == 31.0
    at_home(got, mesh, walk=True)
    np.testing.assert_array_equal(got.rule.steps, [1, 0, 0])
    t = -(start @ n) / (d @ n)                       # where the rule sees the wall
    for share, pixel in ((t - 1e-6, a), (t + 1e-6, b)):
        lon, lat = degrees(start + share * d)
        assert find_nearest_nodes(mesh, np.array([lon]), np.array([lat]))[0] == pixel


@pytest.mark.parametrize("region", ["75 N", "date line", "equator"])
def test_pixels_against_points_on_the_way(region):
    """A chessboard at random of 60 and 20 m, ways over several pixels, diagonal neighbours among them:
    the wall is the one that the nearest pixels of 20,000 points on the way show.  Where the way along it
    meets a second one, the part of the whole way along that is made, unless it meets a wall too.

    Mutants: the neighbours over a side only; the longitudes not wrapped; the first shallow pixel at
    the end taken; only the end of the way along looked at; no second wall; the second one not
    looked at."""
    rng = np.random.default_rng(4)
    mesh, centres = pixels(lambda lon, lat: rng.choice([60.0, 60.0, 20.0], lon.size))
    n = 600
    lon0, lat0 = {"75 N": (20.0, 75.0), "date line": (180.0, 30.0), "equator": (0.0, 0.0)}[region]
    width = 8.0 / np.cos(np.radians(lat0))
    lon = (lon0 + rng.uniform(-width, width, n) + 180.0) % 360.0 - 180.0
    lat = lat0 + rng.uniform(-6.0, 6.0, n)
    a = unit(lon, lat)
    b = a + rng.normal(0.0, 0.06, a.shape)
    b /= np.linalg.norm(b, axis=1)[:, None]
    deep = mesh.depth[(a @ centres.T).argmax(axis=1)] == 60.0
    a, b, lon, lat = a[deep], b[deep], lon[deep], lat[deep]
    ends = np.c_[(*degrees(b), np.full(len(b), 30.0))]
    got = keep(mesh, np.c_[lon, lat, np.full(len(a), 30.0)], ends)
    place = unit(*got.place[:, :2].T)
    seen = {"free": 0, "along": 0, "second": 0, "back": 0, "diagonal": 0}
    for i in range(len(a)):
        shallow = mesh.depth[(centres @ b[i]).argmax()] == 20.0
        if not shallow:
            seen["free"] += 1
            np.testing.assert_array_equal(got.place[i], ends[i])
            continue
        was, met, _share = first_closed(mesh, centres, a[i], b[i], 30.0)
        normal = centres[met] - centres[was]
        shared = [set(e) & {was, met} == {was, met} for e in mesh.elem_nodes[mesh.node_to_elems[was]]]
        seen["diagonal"] += sum(shared[:mesh.node_to_elems_count[was]]) == 1
        d = b[i] - a[i]
        for name in ("along", "second", "back"):
            normal /= np.linalg.norm(normal)
            to = a[i] + d - (d @ normal) * normal
            again = None if name == "back" else first_closed(mesh, centres, a[i], to, 30.0)
            if again is None:
                break
            normal = centres[again[1]] - centres[again[0]]
        seen[name] += 1
        if name == "back":
            np.testing.assert_array_equal(got.place[i, :2], [lon[i], lat[i]])
        else:
            np.testing.assert_allclose(place[i], to / np.linalg.norm(to), rtol=0, atol=1e-13)
    assert min(seen.values()) > 1, seen
    assert (got.place[:, 2] == 30.0).all()
    np.testing.assert_array_equal(got.rule.steps, [seen["along"] + seen["second"], seen["back"], 0])


def _against_a_parallel(south, angle, steps):
    """A steady flow at ``angle`` degrees to the east against a bed of 20 m north of a latitude."""
    mesh, _centres = pixels(lambda lon, lat: np.where(lat > south, 20.0, 60.0), nside=64)
    a, c = np.radians(angle), np.cos(np.radians(south))
    d = 0.05 * np.array([np.cos(a) / c, np.sin(a)])
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(-20.0, 0.0, 100), rng.uniform(south - 1.5, south - 1.0, 100)
    return (d[0], mesh, *drift(mesh, lon, lat, d, steps))


@pytest.mark.parametrize("south, angle, part", [(10.0, 5, 0.85), (10.0, 20, 0.55), (40.0, 20, 0.7),
                                                (40.0, 45, 0.3), (60.0, 20, 0.8)])
def test_a_zigzag_of_pixels_holds_nothing(south, angle, part):
    """No particle stands still where the flow does not point into the notches.

    Mutant: no second wall; at 40 N and 45 degrees 90 % stand in the notches, at 60 N and 20 degrees 39 %."""
    steps = 1000 if angle == 5 else 400
    east, _mesh, way, _before, _state, rule = _against_a_parallel(south, angle, steps)
    assert rule.ever[0].all()
    assert (np.hypot(*way.T) > 1e-6).all(), np.mean(np.hypot(*way.T) <= 1e-6)
    assert way[:, 0].mean() > part * east * (steps // 2)


@pytest.mark.parametrize("south, angle", [(10.0, 45), (10.0, 70), (40.0, 70)])
def test_a_flow_into_the_notches_of_pixels_holds(south, angle):
    """Between the two sides of a notch, each of which sends the particle into the other: there is no way
    along the wall that goes with the flow.  It stands at the start of the step, with the cell of that.

    Mutant: the second wall not looked at behind the way along it."""
    _east, mesh, way, before, state, rule = _against_a_parallel(south, angle, 1000)
    np.testing.assert_array_equal(way, 0.0)
    np.testing.assert_array_equal(state.lon, before.lon)
    node, elem = find(mesh, state.lon, state.lat)
    np.testing.assert_array_equal(state.nearest_node, node)
    np.testing.assert_array_equal(rule.end_elem, elem)
    assert rule.steps[1] >= 500 * 100


def test_pixels_on_the_wall_itself_it_goes_on_along_it():
    """From places in the middle between two centres, to the last digit on this side of it or on that.

    Mutant: the wall just met looked at again on the way along it."""
    from kelp.engine.coast import SLID, along_the_pixels, water_neighbors
    mesh, centres = pixels(lambda lon, lat: np.full(lon.size, 60.0))
    a = int(find_nearest_nodes(mesh, np.array([40.0]), np.array([50.0]))[0])
    b = int(np.argsort(centres @ centres[a])[-2])
    mesh.depth[b] = 20.0
    side = np.cross(centres[a], centres[b])
    n = 200
    start = centres[a] + centres[b] + np.linspace(-0.4, 0.2, n)[:, None] * side / np.linalg.norm(side) * 0.05
    end = start + 0.02 * (centres[b] - centres[a]) + 0.01 * side / np.linalg.norm(side)
    ends = *degrees(start), *degrees(end)
    _lon, _lat, found = along_the_pixels(
        *ends, np.full(n, a), find(mesh, *ends[:2])[1], np.full(n, 30.0), mesh.depth, mesh.node_to_elems,
        mesh.node_to_elems_count, mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat, water_neighbors(mesh))
    np.testing.assert_array_equal(found, SLID)


def test_pixels_own_bed_and_a_seed_below_it():
    """On the bed of the pixel, exactly its depth; the room keeps the element of the place.

    Mutant: the number of the pixel written into the room."""
    mesh, centres = pixels(lambda lon, lat: np.full(lon.size, 20.0))
    a = int(find_nearest_nodes(mesh, np.array([10.0]), np.array([10.0]))[0])
    b = int(np.argsort(centres @ centres[a])[-2])
    ends = [degrees(0.52 * centres[a] + 0.48 * centres[b]), degrees(0.48 * centres[a] + 0.52 * centres[b])]
    got = keep(mesh, [[*ends[0], 19.0], [*ends[0], 30.0]], [[*ends[1], 25.0], [*ends[0], 30.0]], walk=True)
    np.testing.assert_array_equal(got.place, [[*ends[1], 20.0], [*ends[0], 20.0]])
    at_home(got, mesh, walk=True)
    np.testing.assert_array_equal(got.rule.steps, [0, 0, 2])
    np.testing.assert_array_equal(got.rule.beds(got.state, np.array([True, False])), [20.0, np.inf])


def test_pixels_and_land():
    """An island of dry pixels between two ends.  Behind it the bed is shallow: no wall, the particle
    stands on the bed where it came to.  The way along a wall that leads onto the land is not made.
    A wall at the date line is met before land that lies 20 degrees back.

    Mutants: land not looked at on the way; not looked at on the way along; the longitudes of the way
    not wrapped."""
    # dry between 10 and 20 E, shallow east of that
    mesh, _centres = pixels(lambda lon, lat: np.where(lon > 15.0, 20.0, 60.0),
                            wet=lambda lon, lat: ~((np.abs(lon - 15.0) < 5.0) & (np.abs(lat) < 15.0)))
    start, end = [5.0, 0.5], [27.0, 0.5]
    assert (find(mesh, *np.array([start, end]).T)[1] >= 0).all()
    got = keep(mesh, [*start, 30.0], [*end, 30.0])
    np.testing.assert_array_equal(got.place, [[*end, 20.0]])
    np.testing.assert_array_equal(got.rule.steps, [0, 0, 1])
    # shallow east of 0 E; the way along that wall leads to the north-west, over a dry strip
    def strip(lon, lat):
        return ~((lon > -30.0) & (lon < -6.0) & (lat > 4.0) & (lat < 7.5))

    start, end = [-1.57, -0.83], [5.69, 28.64]
    for wet, steps in ((None, [1, 0, 0]), (strip, [0, 1, 0])):
        mesh, _centres = pixels(lambda lon, lat: np.where(lon > 0.0, 20.0, 60.0), wet=wet)
        assert (find(mesh, [start[0], end[0], -14.0], [start[1], end[1], 12.3])[1] >= 0).all()
        got = keep(mesh, [*start, 30.0], [*end, 30.0])
        np.testing.assert_array_equal(got.rule.steps, steps)
        want = [-14.0, 12.3] if wet is None else start
        np.testing.assert_allclose(got.place[0, :2], want, rtol=0, atol=0.05)
    mesh, _centres = pixels(lambda lon, lat: np.where(lon < 0.0, 20.0, 60.0),
                            wet=lambda lon, lat: ~((np.abs(lon - 150.0) < 6.0) & (np.abs(lat) < 20.0)))
    got = keep(mesh, [177.5, 0.5, 30.0], [-176.0, 0.5, 30.0])
    np.testing.assert_array_equal(got.rule.ever, [[True], [False]])
