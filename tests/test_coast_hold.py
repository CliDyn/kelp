"""Icebergs at a coast and at the front of an ice shelf (``kelp.engine.coast``), and beside the
beaching model.

An iceberg pushed against an edge slides along it; what is left of the motion is worked out by
hand here from the metric of the run: ``M`` metres per degree of latitude, ``M cos(lat)`` per
degree of longitude, with the latitude of the step start.

The mesh is a box of 5 x 5 nodes (0..4 degrees, 32 triangles).  Its twin has an ice shelf over
the two eastern columns of cells: the elements with 2 < lon < 4 start at a deeper level
(``elem_ulevels`` 2) and so do the nodes with lon 3 and 4 (``node_first_layer`` 1); a node on the
shelf front (lon 2) belongs to open water.  An element of the column next to the front therefore
has open nodes.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.tracking as tracking
from kelp.core.io import VelocityField
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.core.particles import make_state
from kelp.engine import coast
from kelp.core.mesh import Mesh, build_boundary_info, find_containing_elements, find_nearest_nodes
from kelp.engine.coast import OFF_EDGE_M, hold_at_coast, shelf_elements
from kelp.numerics.integrators import euler_step
from tests import _gen_golden_stores as gs
from tests.test_live_statuses import _hook, _state, _statuses, _vel

BERG = (int(S.SURFACED), int(R.ICEBERG))
#: the metadata an ice shelf is known by
SOURCES = ("elem_ulevels", "node_first_layer")
DAY = 86400.0
#: metres per degree of latitude (the metric of the run), and the distance kept from an edge in
#: degrees of latitude
M = 111120.0
OFF = OFF_EDGE_M / M


def _box(*sources):
    """The box; with ``sources`` the ice shelf in these metadata arrays."""
    mesh = gs._mesh(depth=50.0)
    shelf = {"elem_ulevels": np.where(mesh.elem_center_lon > 2.0, 2, 1).astype(np.int32),
             "node_first_layer": (mesh.nodes_lon > 2.5).astype(np.int32)}
    mesh.metadata = {**(mesh.metadata or {}), **{name: shelf[name] for name in sources}}
    return mesh


def _push(start, end):
    """The velocity (m/s) that leads from ``start`` to ``end`` in a day."""
    return ((end[0] - start[0]) * M * np.cos(np.radians(start[1])) / DAY,
            (end[1] - start[1]) * M / DAY)


def _step(mesh, start, end, *, failed=False, pair=BERG, first=False, why=R.OUT_OF_BOUNDS):
    """``(before, after, state, held)`` of one particle that began a step of a day at ``start`` with
    the status and reason ``pair``, no known nearest node and the velocity towards ``end``;
    ``held`` is 2 for one that slid.  A failed step is ``OUTSIDE`` at ``start`` (the step function
    puts it back), any other one ends at ``end``."""
    before = make_state([start[0]], [start[1]])
    before = before.replace(status=np.array([pair[0]], np.int32),
                            failure_reason=np.array([pair[1]], np.int8))
    after = before.replace(lon=np.array([end[0]]), lat=np.array([end[1]]), z=np.array([-0.0]),
                           u=np.array([_push(start, end)[0]]), v=np.array([_push(start, end)[1]]))
    if failed:
        after = after.replace(lon=before.lon.copy(), lat=before.lat.copy(),
                              status=np.array([S.OUTSIDE], np.int32),
                              failure_reason=np.array([why], np.int8))
    state, held, slid = hold_at_coast(before, after, before.status, before.failure_reason, mesh,
                                      shelf=shelf_elements(mesh), first=np.array([first]),
                                      seconds=DAY)
    assert held.dtype == slid.dtype == np.uint8 and held.shape == slid.shape == (1,)
    assert not (held[0] and slid[0])
    return before, after, state, int(held[0]) + 2 * int(slid[0])


def _pair(state):
    return int(state.status[0]), int(state.failure_reason[0])


def _at(state):
    return float(state.lon[0]), float(state.lat[0])


def test_shelf_elements():
    """Both metadata arrays give the two eastern columns (16 of 32 elements), also with a vertex
    padded by -1; None without the metadata and when no element lies under a shelf.

    Mutant: the padding read as the last node (which lies under the shelf) -> red (32)."""
    east = _box().elem_center_lon > 2.0
    assert int(east.sum()) == 16
    for sources in (("elem_ulevels",), ("node_first_layer",), SOURCES):
        np.testing.assert_array_equal(shelf_elements(_box(*sources)), east)
    padded = _box("node_first_layer")
    padded.elem_nodes = np.column_stack([padded.elem_nodes, np.full(32, -1, np.int32)])
    np.testing.assert_array_equal(shelf_elements(padded), east)
    assert shelf_elements(_box()) is None
    none = _box(*SOURCES)
    none.metadata.update(elem_ulevels=np.ones(32, np.int32), node_first_layer=np.zeros(25, int))
    assert shelf_elements(none) is None


@pytest.mark.parametrize("why", [R.INTERPOLATION_FAILED, R.OUT_OF_BOUNDS])
def test_failed_step_is_held(why):
    """An iceberg pushed straight against the edge is back at its start: the position, the depth
    +0.0, the pair (6, 12), the nearest node of the start although the state knew none (-1),
    ``held`` 1, and it is at rest.  So is one without a velocity.  ``after`` itself is not changed.

    Mutants: the nearest node taken from ``before`` -> red (-1); the velocity it was pushed with
    kept -> red."""
    mesh = _box()
    _before, after, state, held = _step(mesh, (3.6, 1.7), (4.4, 1.7), failed=True, why=why)
    assert held == 1 and _pair(state) == BERG and _at(state) == (3.6, 1.7)
    assert state.z[0] == 0.0 and not np.signbit(state.z[0])
    node = int(state.nearest_node[0])
    assert (mesh.nodes_lon[node], mesh.nodes_lat[node]) == (4.0, 2.0)
    assert (state.u[0], state.v[0]) == (0.0, 0.0) and after.u[0] > 1.0
    assert _pair(after) == (int(S.OUTSIDE), int(why)) and after.nearest_node[0] == -1
    for still in ((3.6, 1.7), (np.nan, 1.7)):
        _before, _after, state, held = _step(mesh, (3.6, 1.7), still, failed=True, why=why)
        assert held == 1 and _at(state) == (3.6, 1.7) and (state.u[0], state.v[0]) == (0.0, 0.0)


def test_held_after_the_real_step_function():
    """Euler steps of a day at 1 m/s eastward (0.78 degrees), seven of them: an iceberg from
    (1.5, 1.5) moves in the first three, then stands still in the last element before the edge,
    ``held`` in each step; an iceberg seeded outside the box is ``OUTSIDE`` from the first step
    on, a surfaced passive particle beside the first iceberg from the fourth.

    Mutant: the failed step not looked for -> red (the iceberg is ``OUTSIDE``)."""
    mesh = _box()
    ones = np.ones(mesh.n_elements)
    vel = VelocityField(u=ones, v=0.0 * ones, eta=np.zeros(mesh.n_nodes))
    state = make_state([1.5, 5.0, 1.5], [1.5, 1.5, 1.5])
    state = state.replace(status=np.full(3, S.SURFACED, np.int32),
                          failure_reason=np.array([R.ICEBERG, R.ICEBERG, R.SURFACE_HIT], np.int8))
    lons, helds = [], []
    for g in range(7):
        before = state
        after = tracking._step_mobile(euler_step, state, vel, mesh, 86400.0, 1.0, layer=0)
        state, held, slid = hold_at_coast(before, after, before.status, before.failure_reason,
                                          mesh, shelf=None, first=np.full(3, g == 0),
                                          seconds=86400.0)
        assert not slid.any()
        lons.append(float(state.lon[0]))
        helds.append(held.tolist())
    assert helds == [[0, 0, 0]] * 3 + [[1, 0, 0]] * 4
    assert 1.5 < lons[0] < lons[1] < lons[2] < 4.0 and set(lons[3:]) == {lons[2]}
    assert _statuses(state) == [S.SURFACED, S.OUTSIDE, S.OUTSIDE]
    assert int(state.failure_reason[0]) == int(R.ICEBERG)
    assert state.lon[2] == lons[2]


@pytest.mark.parametrize("why", [R.INTERPOLATION_FAILED, R.OUT_OF_BOUNDS])
@pytest.mark.parametrize("sources", [(), SOURCES], ids=["no shelf", "shelf"])
def test_seed_on_land_goes_out(sources, why):
    """An iceberg that starts in no element stays ``OUTSIDE`` with the reason of its failure, in
    its first step and in a later one, also beside a node under the shelf.

    Mutant: the hold without the test of the start element -> red (held)."""
    mesh = _box(*sources)
    for first in (True, False):
        _b, after, state, held = _step(mesh, (4.6, 2.1), (4.6, 2.1), failed=True, first=first,
                                       why=why)
        assert held == 0 and state is after and _pair(state) == (int(S.OUTSIDE), int(why))


@pytest.mark.parametrize("sources", [("elem_ulevels",), ("node_first_layer",)],
                         ids=lambda s: s[0])
def test_start_under_shelf_goes_out(sources):
    """An iceberg released under the shelf is ``OUTSIDE`` / ``OUT_OF_BOUNDS`` at its release
    position after its first step, wherever that step ended; if the step failed it keeps the
    reason of the failure.  In a later step it is never held.

    Mutant: no test of the start -> red (held at the start)."""
    mesh = _box(*sources)
    start = (2.3, 1.2)
    for end in ((3.5, 1.2), (1.5, 1.2)):                # further in, and out of the cavity
        _b, _a, state, held = _step(mesh, start, end, first=True)
        assert held == 0 and _at(state) == start
        assert _pair(state) == (int(S.OUTSIDE), int(R.OUT_OF_BOUNDS))
        node = int(state.nearest_node[0])
        assert (mesh.nodes_lon[node], mesh.nodes_lat[node]) == (2.0, 1.0)
    _b, after, state, held = _step(mesh, start, start, first=True, failed=True,
                                   why=R.INTERPOLATION_FAILED)
    assert held == 0 and state is after
    for kw in (dict(), dict(failed=True)):
        _b, after, state, held = _step(mesh, start, (3.5, 1.2), first=False, **kw)
        assert held == 0 and state is after, kw


@pytest.mark.parametrize("sources, end", [
    (("elem_ulevels",), (3.2, 1.6)), (("node_first_layer",), (3.2, 1.6)),
    (("elem_ulevels",), (2.2, 2.1)), (("node_first_layer",), (2.2, 2.1)), (SOURCES, (2.2, 2.1)),
], ids=["elem_ulevels", "node_first_layer", "front element, elem_ulevels",
        "front element, node_first_layer", "front element, both"])
def test_arrival_under_shelf_slides_along_the_front(sources, end):
    """An iceberg from open water that ends its step under the shelf slides along the front (the
    meridian of 2 degrees): it goes as far north as the step would and no further east; in the
    front column too, where the nearest node is one of open water.  Pushed straight at the front it
    is held.  A step that ends in open water is not changed (``after`` itself).

    Mutants: the shelf found by the nearest node alone -> red (front element, not stopped); the
    shelf not an edge of the path -> red (it goes in)."""
    mesh = _box(*sources)
    for first in (True, False):
        _b, _a, state, held = _step(mesh, (1.5, 1.4), end, first=first)
        assert held == 2 and _pair(state) == BERG
        assert _at(state) == pytest.approx((1.5, end[1]), abs=1e-12)
        assert state.u[0] == pytest.approx(0.0, abs=1e-12)
        assert state.v[0] == pytest.approx((end[1] - 1.4) * M / DAY, rel=1e-12)
        assert mesh.nodes_lat[state.nearest_node[0]] == 2.0
        _b, _a, state, held = _step(mesh, (1.5, 1.4), (end[0], 1.4), first=first)
        assert held == 1 and _pair(state) == BERG and _at(state) == (1.5, 1.4)
        assert state.nearest_node[0] >= 0 and state.u[0] == 0.0
        _b, after, state, held = _step(mesh, (1.5, 1.4), (1.8, 1.1), first=first)
        assert held == 0 and state is after


@pytest.mark.parametrize("pair", [(S.SURFACED, R.SURFACE_HIT), (S.SURFACED, R.FROZEN_IN),
                                  (S.ALIVE, R.NONE), (S.ALIVE, R.ICEBERG)])
def test_other_surfaced_not_held(pair):
    """Only the pair (``SURFACED``, ``ICEBERG``) is held: for a surfaced particle with another
    reason and for an alive one ``after`` is returned as it is, after a failed step, an arrival
    under the shelf and a release there.

    Mutant: the reason not tested -> red (``SURFACED`` with the reasons 3 and 11 held)."""
    mesh = _box(*SOURCES)
    for start, kw in (((1.5, 1.4), dict(failed=True)), ((1.5, 1.4), {}),
                      ((3.5, 1.2), dict(first=True))):
        _b, after, state, held = _step(mesh, start, (3.2, 1.6), pair=pair, **kw)
        assert held == 0 and state is after, (start, kw)


def test_no_shelf_no_search(monkeypatch):
    """Without a shelf no element is searched in a step in which no iceberg failed; one failed
    iceberg among three costs a search for two positions, its start and its end.

    Mutant: the start of every iceberg located -> red."""
    sizes = []
    real = coast.find_containing_elements

    def spy(mesh, lons, lats, nodes):
        sizes.append(len(lons))
        return real(mesh, lons, lats, nodes)

    monkeypatch.setattr(coast, "find_containing_elements", spy)
    mesh = _box()
    before = _state(mesh, [1.5, 2.5, 3.6], [1.4] * 3, [S.SURFACED] * 3, reasons=[R.ICEBERG] * 3)
    before = before.replace(u=np.ones(3), v=np.zeros(3))
    kw = dict(shelf=None, first=np.ones(3, bool), seconds=DAY)
    state, held, slid = hold_at_coast(before, before, before.status, before.failure_reason, mesh,
                                      **kw)
    assert state is before and held.tolist() == slid.tolist() == [0, 0, 0] and sizes == []
    after = before.replace(status=np.array([S.SURFACED, S.SURFACED, S.OUTSIDE], np.int32))
    state, held, slid = hold_at_coast(before, after, before.status, before.failure_reason, mesh,
                                      **kw)
    # the start of the one, and where it ends
    assert held.tolist() == [0, 0, 1] and not slid.any() and sizes == [1, 1]


# ---------------------------------------------------------------------------
# sliding along the edge
# ---------------------------------------------------------------------------

def _mesh_of(lon, lat, elems):
    """A mesh of the given nodes and elements (triangles or quads), ready for searches."""
    from kelp.core.mesh import build_node_to_elems, build_search
    lon, lat, elems = np.asarray(lon, float), np.asarray(lat, float), np.asarray(elems, np.int32)
    table, count = build_node_to_elems(lon.size, elems)
    mesh = Mesh(name="coast", nodes_lon=lon, nodes_lat=lat, elem_nodes=elems, node_to_elems=table,
                node_to_elems_count=count, elem_center_lon=lon[elems].mean(axis=1),
                elem_center_lat=lat[elems].mean(axis=1), depth=np.full(lon.size, 50.0),
                sigma=np.array([0.0, 1.0]))
    build_search(mesh)
    build_boundary_info(mesh)
    return mesh


def _above(coast_lon, coast_lat, *, quads=False, top=3.0):
    """The water north of a coast of straight pieces, up to ``top`` degrees above its first point,
    in one row of cells per degree of latitude or so."""
    x, y = np.asarray(coast_lon, float), np.asarray(coast_lat, float)
    n, rows = x.size, 4
    lat = np.concatenate([y + (y[0] + top - y) * r / (rows - 1) for r in range(rows)])
    elems = []
    for r in range(rows - 1):
        for i in range(n - 1):
            a = r * n + i
            elems += ([(a, a + 1, a + n + 1, a + n)] if quads
                      else [(a, a + 1, a + n + 1), (a, a + n + 1, a + n)])
    return _mesh_of(np.tile(x, rows), lat, elems)


def _drive(mesh, start, push, steps, *, seconds=21600.0):
    """The track of an iceberg under the constant velocity ``push`` (m/s) in Euler steps, as the
    step loop makes it: ``(lon, lat, held, slid, u, v)`` after every step."""
    state = make_state([start[0]], [start[1]])
    state = state.replace(status=np.array([BERG[0]], np.int32),
                          failure_reason=np.array([BERG[1]], np.int8))
    u, v = np.full(mesh.n_elements, push[0]), np.full(mesh.n_elements, push[1])
    vel = VelocityField(u=u, v=v, eta=np.zeros(mesh.n_nodes))
    out = []
    for g in range(steps):
        before = state
        after = tracking._step_mobile(euler_step, state, vel, mesh, seconds, 1.0, layer=0)
        state, held, slid = hold_at_coast(before, after, before.status, before.failure_reason,
                                          mesh, shelf=None, first=np.array([g == 0]),
                                          seconds=seconds)
        assert _pair(state) == BERG
        node = find_nearest_nodes(mesh, state.lon, state.lat)
        assert node[0] == state.nearest_node[0]
        assert find_containing_elements(mesh, state.lon, state.lat, node)[1][0], (g, _at(state))
        out.append((*_at(state), int(held[0]), int(slid[0]), float(state.u[0]),
                    float(state.v[0])))
    return np.array(out).T


@pytest.mark.parametrize("quads", [False, True], ids=["triangles", "quads"])
def test_slides_along_a_straight_coast(quads):
    """A coast along the parallel of 60 N, water to the north of it: pushed with (0.3, -0.2) m/s
    from 0.05 degrees above it, an iceberg keeps its latitude and goes 0.3 m/s east, that is
    0.3 * 21600 / (111120 cos(60.05)) degrees in each step, through the cells of the coast; its
    velocity is (0.3, 0).

    Mutants: held as before -> red; the metric without the cosine -> red; the velocity it was
    pushed with kept -> red."""
    mesh = _above(np.arange(0.0, 6.1, 0.5), np.full(13, 60.0), quads=quads)
    lon, lat, held, slid, u, v = _drive(mesh, (0.4, 60.05), (0.3, -0.2), 40)
    # 0.2 m/s are 0.03888 degrees in a step: the first ends above the coast, the others do not
    assert not held.any() and slid.tolist() == [0] + [1] * 39
    assert lat == pytest.approx(60.05 - 0.2 * 21600 / M, abs=1e-12)
    step = 0.3 * 21600 / (M * np.cos(np.radians(lat[0])))
    assert np.diff(lon) == pytest.approx(step, rel=1e-9) and lon[-1] > 4.9
    assert u[1:] == pytest.approx(0.3, rel=1e-12) and v[1:] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("shift", [0.0, 177.1], ids=["greenwich", "antimeridian"])
def test_two_hundred_slides_along_a_slope(shift):
    """A straight coast that rises by 1 degree of latitude over 2 of longitude, at 60 N, and a push
    of (0.05, -0.1) m/s.  What is left is its part along the coast, whose direction in metres is
    ``(2 cos(lat), 1)``: 200 slides of an hour keep the distance from the coast and never leave the
    mesh, also across the antimeridian.

    Mutants: the direction of the edge taken in degrees -> red; the longitudes not wrapped -> red
    (antimeridian)."""
    x = np.arange(0.0, 6.1, 0.5)
    lons = (x + shift + 180.0) % 360.0 - 180.0
    mesh = _above(lons, 60.0 + 0.5 * x)
    lon, lat, held, slid, u, v = _drive(mesh, (lons[6], 61.5 + 1e-3), (0.05, -0.1), 200,
                                        seconds=3600.0)
    assert not held.any() and slid.all()
    if shift:                              # 19 km to the west, over the antimeridian
        assert lon[0] < -179.8 and lon[-1] > 179.7
    lon = (lon - shift + 180.0) % 360.0 - 180.0
    assert lat - (60.0 + 0.5 * lon) == pytest.approx(1e-3, abs=1e-9)
    at = np.r_[61.501, lat[:-1]]
    east = 2.0 * np.cos(np.radians(at))
    along = (0.05 * east - 0.1) / np.hypot(east, 1.0)
    assert u == pytest.approx(along * east / np.hypot(east, 1.0), rel=1e-9)
    assert v == pytest.approx(along / np.hypot(east, 1.0), rel=1e-9)
    assert np.diff(np.r_[61.501, lat]) == pytest.approx(v * 3600.0 / M, rel=1e-6)


def test_corner():
    """The north-eastern corner of the box, pushed at with (1, 1) m/s from (3.6, 3.8): the first
    step meets the northern edge and slides east, but only up to a centimetre from the eastern
    one; the second slides north along that, up to a centimetre from the northern one; from then
    on the iceberg is held, at rest.  Pushed away it leaves at once.

    Mutants: the slide through the second edge -> red (it leaves the mesh); the iceberg held where
    a second edge is met -> red (it stays at the start)."""
    mesh = _box()
    lon, lat, held, slid, u, v = _drive(mesh, (3.6, 3.8), (1.0, 1.0), 5, seconds=DAY)
    assert slid.tolist() == [1, 1, 0, 0, 0] and held.tolist() == [0, 0, 1, 1, 1]
    c = np.cos(np.radians(3.8))
    assert (lon[0], lat[0]) == pytest.approx((4.0 - OFF / c, 3.8), abs=1e-12)
    assert u[0] == pytest.approx((0.4 * c - OFF) * M / DAY, rel=1e-9) and v[0] == 0.0
    assert (lon[1], lat[1]) == pytest.approx((lon[0], 4.0 - OFF), abs=1e-12)
    assert (lon[2:] == lon[1]).all() and (lat[2:] == lat[1]).all()
    assert not u[2:].any() and not v[2:].any()
    back = _drive(mesh, (lon[-1], lat[-1]), (-1.0, -1.0), 1, seconds=DAY)
    assert back[2:4].ravel().tolist() == [0, 0] and back[0, 0] < 3.3


def test_bay_with_two_bends():
    """A coast that turns into the water by 17 degrees and back: along the bends the iceberg goes
    on, although a slide of a whole step (6.5 km) would run into the piece behind the bend; it is
    never held.  In a bay whose far side faces the push it stays, at the foot of that side.

    Mutant: the iceberg held where a second edge is met -> red (it stays before the first
    bend)."""
    mesh = _above([0.0, 1.0, 2.0, 3.0, 4.0], [0.0, 0.0, 0.3, 0.3, 0.3])
    lon, lat, held, slid, _u, _v = _drive(mesh, (0.5, 0.01), (0.3, -0.05), 50)
    assert not held.any() and slid.sum() > 40
    assert lon[-1] > 3.0 and 0.3 < lat[-1] < 0.32
    mesh = _above([0.0, 1.0, 2.0, 2.2, 4.0], [0.0, 0.0, 0.0, 1.0, 1.0])
    lon, lat, held, slid, _u, _v = _drive(mesh, (1.6, 0.01), (0.3, -0.1), 30)
    assert held[-10:].all() and slid[:3].all()
    # a centimetre before the line from (2, 0) to (2.2, 1)
    assert lon[-1] == pytest.approx(2.0 + 0.2 * lat[-1], abs=2 * OFF) and lat[-1] < 0.011


@pytest.mark.parametrize("quads", [False, True], ids=["triangles", "quads"])
def test_jagged_coast(quads):
    """A coast whose points lie up to 1.1 km off a straight line, cells of 5.5 km and a push of
    (0.2, -0.09) m/s in steps of 6 h (4.3 km): over 200 steps each of six icebergs stays in the
    mesh and gets more than 80 % of the way of 864 km that the current alone would take it.

    Mutant: the iceberg held where a second edge is met -> red (stopped for good within some
    cells)."""
    x = np.arange(0.0, 9.01, 0.05)
    mesh = _above(x, np.random.default_rng(7).uniform(-0.01, 0.01, x.size), quads=quads, top=0.5)
    for start in np.linspace(0.02, 0.4, 6):
        lon, _lat, held, slid, _u, _v = _drive(mesh, (start, 0.02), (0.2, -0.09), 200)
        assert (lon[-1] - start) * M > 0.8 * 0.2 * 21600 * 200 and slid.sum() > 100
        assert held.sum() < 5


def test_start_on_the_edge():
    """An iceberg exactly on the edge slides along it, a centimetre inside from then on; pushed
    straight at it, it stays where it is.

    Mutant: no distance kept from the edge -> red."""
    mesh = _box()
    c = np.cos(np.radians(1.7))
    _b, _a, state, held = _step(mesh, (4.0, 1.7), (4.5, 1.9), failed=True)
    assert held == 2 and _at(state) == pytest.approx((4.0 - OFF / c, 1.9), abs=1e-12)
    assert state.lon[0] < 4.0
    _b, _a, state, held = _step(mesh, (4.0, 1.7), (4.5, 1.7), failed=True)
    assert held == 1 and _at(state) == (4.0, 1.7)


def test_straight_path_after_a_failed_stage():
    """A step whose later stage failed although the straight path of its first velocity stays in
    the mesh: the iceberg takes that path, and counts as deflected.

    Mutant: such a berg held -> red."""
    mesh = _box()
    _b, _a, state, held = _step(mesh, (3.6, 1.7), (3.8, 2.2), failed=True)
    assert held == 2 and _at(state) == pytest.approx((3.8, 2.2), abs=1e-12)
    assert (state.u[0], state.v[0]) == pytest.approx(_push((3.6, 1.7), (3.8, 2.2)), rel=1e-12)


# ---------------------------------------------------------------------------
# beside the beaching model
# ---------------------------------------------------------------------------

def test_on_failure_leaves_icebergs(monkeypatch):
    """Failed steps beside a shallow coast (0.5 m, inside the 0.6 m zone) with ``on_failure``: a
    particle that was an iceberg at the step start stays ``OUTSIDE`` with its reason; a
    frozen-in, a surfaced and an alive one become ``BEACHED`` with the reason 0 as before.
    Without ``prev_reason`` all four become ``BEACHED``.

    Mutants: ``prev_reason`` not used -> red (the iceberg beaches); ``coastal_set`` used for the
    failed particles too -> red (the frozen-in one stays ``OUTSIDE``)."""
    mesh = gs._mesh(depth=0.5)
    st = _state(mesh, [2.0] * 4, [2.1] * 4, [S.OUTSIDE] * 4, reasons=[R.OUT_OF_BOUNDS] * 4)
    prev = np.array([S.SURFACED, S.SURFACED, S.SURFACED, S.ALIVE], dtype=np.int32)
    out = _hook(st, prev, mesh, _vel(mesh), ["on_failure"])
    assert _statuses(out) == [S.BEACHED] * 4

    real = tracking._apply_beaching_hook
    prev_reason = np.array([R.ICEBERG, R.FROZEN_IN, R.SURFACE_HIT, R.NONE], dtype=np.int8)
    monkeypatch.setattr(tracking, "_apply_beaching_hook",
                        lambda *a: real(*a, prev_reason=prev_reason))
    out = _hook(st, prev, mesh, _vel(mesh), ["on_failure"])
    assert _statuses(out) == [S.OUTSIDE, S.BEACHED, S.BEACHED, S.BEACHED]
    assert out.failure_reason.tolist() == [int(R.OUT_OF_BOUNDS), 0, 0, 0]


def test_criteria_skip_icebergs():
    """On a dry node in an element at the edge the criteria ``depth``, ``coastal_element`` and
    ``stochastic`` (with certainty) beach a surfaced particle and never an iceberg, which keeps
    its status and reason.

    Mutant: ``ICEBERG`` not left out of ``coastal_set`` -> red (beached by each criterion)."""
    mesh = gs._mesh(depth=0.1)
    st = _state(mesh, [0.2] * 2, [0.2] * 2, [S.SURFACED] * 2, reasons=[R.ICEBERG, R.SURFACE_HIT])
    for crit, kw in ((["depth"], {}), (["coastal_element"], {}), (["stochastic"], {"t_beach": 1.0}),
                     (["depth", "coastal_element", "stochastic", "on_failure"], {"t_beach": 1.0})):
        out = _hook(st, st.status, mesh, _vel(mesh), crit, **kw)
        assert _statuses(out) == [S.SURFACED, S.BEACHED], crit
        assert out.failure_reason.tolist() == [int(R.ICEBERG), 0], crit
