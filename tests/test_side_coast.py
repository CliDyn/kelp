"""Icebergs at the coast of a mesh with the velocity on the cell sides (``kelp.engine.coast``).

There the mesh goes on over a ring of dry cells, or ends at land that has no cell, or ends at the
open edge of a regional grid; the sides tell which.  An iceberg slides along the first two and
leaves through the third.

The meshes: tripolar grids with either north fold and land at the seam, beside the fold and in the
open; a regional box with land at parts of its border; the four tiles of
``tests/test_side_reader_contract.py``, whose axes point in four directions.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.core.config import MeshConfig
from kelp.core.mesh import (build_elem_neighbors, build_search, find_containing_elements,
                            find_nearest_nodes)
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.core.particles import make_state
from kelp.engine.coast import (OFF_EDGE_M, hold_at_coast, shelf_elements, slide_along_edge,
                               water_neighbors)
from kelp.readers.nemo._layout import nemo_cgrid_to_canonical
from kelp.readers.nemo._mesh import build_nemo_cgrid_mesh
from tests import _side_reader
from tests import test_side_reader_contract as contract
from tests._nemo_cgrid_orca import NC, canon_layout
from tests.test_nemo_cgrid import _ji, _orca_fields

#: metres per degree of latitude, and the length of a step
M, HOUR = 111120.0, 3600.0
#: the edges of a cell as its corners SW, SE, NE, NW give them, and their places in ``cell_sides``
EDGES = {"S": (0, 2), "E": (1, 1), "N": (2, 3), "W": (3, 0)}


def _orca(fold, land=()):
    """The tripolar grid with ``land`` at the raster cells ``(j, i)``."""
    _, flon, flat, tmask, *_ = _orca_fields(fold, True)
    layout = canon_layout(fold)
    for j, i in land:
        tmask[j, i] = 0.0
    mesh = build_nemo_cgrid_mesh(flon, flat, nemo_cgrid_to_canonical(tmask, layout, "T"),
                                 layout=layout)
    build_search(mesh)
    return mesh


def _coasts(fold):
    """Land at the seam, on the fold beside its pivots, and in the open water."""
    J = canon_layout(fold).J
    return _orca(fold, [(4, 1), (5, NC), (7, 1), (J, 5), (J, 6), (J, 15), (3, 9), (3, 10), (6, 12)])


def _box(wet, *, west=10.0, south=40.0, step=(0.5, 0.4)):
    """A regional grid with the cells ``wet``; its corners are at ``west + i step``, ``south +
    j step``.  Row 0 and column 0 have no cell: they say what lies behind the first sides."""
    j, i = np.mgrid[0:wet.shape[0], 0:wet.shape[1]]
    mesh = build_nemo_cgrid_mesh(west + step[0] * i, south + step[1] * j, wet)
    build_search(mesh)
    return mesh


def _border():
    """Water to the border of the grid, but land at parts of all four sides and in the middle."""
    wet = np.ones((14, 16))
    for land in (np.s_[0, 3:8], np.s_[5:, 0], np.s_[-1, 9:], np.s_[6, 6:9], np.s_[6:9, 10],
                 np.s_[2:5, -1]):
        wet[land] = 0.0
    return _box(wet)


def _tiles(folder):
    contract._write(folder, contract.Flow.uniform(0.0, 0.0))
    return _side_reader.SideReader.load_mesh(MeshConfig(meshpath=str(folder / "grid.nc")))


@pytest.fixture(params=["T fold", "F fold", "box", "tiles"])
def mesh(request, tmp_path):
    return {"T fold": lambda: _coasts("T"), "F fold": lambda: _coasts("F"), "box": _border,
            "tiles": lambda: _tiles(tmp_path)}[request.param]()


def _wrap(lon):
    return (lon + 180.0) % 360.0 - 180.0


def _find(mesh, lon, lat):
    """The cell at a point (-1: none) and whether it is wet."""
    e, ok = find_containing_elements(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat))
    e = np.where(ok, e, -1)
    return e, ok & (mesh.sides.cell_levels[e] > 0)


def _push(mesh, lon, lat, u, v, *, first=False, neighbors=None):
    """``(state, held, slid)`` after a step of an hour with the velocity ``u``, ``v`` straight on,
    which fails as in the step functions where no cell lies at its end."""
    lon, lat, u, v = np.broadcast_arrays(*(np.atleast_1d(np.asarray(a, float)) for a in (lon, lat, u, v)))
    n = lon.size
    before = make_state(lon, lat).replace(status=np.full(n, S.SURFACED, np.int32),
                                          failure_reason=np.full(n, R.ICEBERG, np.int8))
    lon1 = _wrap(lon + u * HOUR / (M * np.cos(np.deg2rad(lat))))
    lat1 = lat + v * HOUR / M
    ok = _find(mesh, lon1, lat1)[0] >= 0
    after = before.replace(
        lon=np.where(ok, lon1, lon), lat=np.where(ok, lat1, lat), u=u.copy(), v=v.copy(),
        status=np.where(ok, S.SURFACED, S.OUTSIDE).astype(np.int32),
        failure_reason=np.where(ok, R.ICEBERG, R.INTERPOLATION_FAILED).astype(np.int8))
    return hold_at_coast(before, after, before.status, before.failure_reason, mesh,
                         shelf=shelf_elements(mesh), first=np.full(n, first), seconds=HOUR,
                         neighbors=neighbors)


def _pairs(state):
    return list(zip(state.status.tolist(), state.failure_reason.tolist()))


BERG, GONE = (int(S.SURFACED), int(R.ICEBERG)), (int(S.OUTSIDE), int(R.OUT_OF_BOUNDS))


# ---------------------------------------------------------------------------
# what lies behind an edge
# ---------------------------------------------------------------------------

def test_neighbours_and_sides(mesh):
    """Behind each edge of a wet cell: -1 where the side is closed, the other cell of the side, or
    -2 where the side is open and has none.  The table on the mesh keeps its own numbers, and
    icebergs cannot enter the dry cells.

    Mutants, each red: the edges taken in the order of the sides (W, E, S, N); the table on the
    mesh changed."""
    sides, table = mesh.sides, build_elem_neighbors(mesh).copy()
    users = [[] for _ in range(sides.n_sides)]
    for e in range(sides.n_wet):
        for side in sides.cell_sides[e]:
            users[side].append(e)
    got, want = water_neighbors(mesh)[:sides.n_wet], np.empty((sides.n_wet, 4), int)
    for e in range(sides.n_wet):
        for edge, place in EDGES.values():
            side = sides.cell_sides[e, place]
            other = [cell for cell in users[side] if cell != e]
            want[e, edge] = -1 if sides.closed_sides[side] else (other or [-2])[0]
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(build_elem_neighbors(mesh), table)
    np.testing.assert_array_equal(np.flatnonzero(shelf_elements(mesh)),
                                  np.arange(sides.n_wet, mesh.n_elements))
    assert (want == -1).sum() > 20


# ---------------------------------------------------------------------------
# pushes in every direction
# ---------------------------------------------------------------------------

def _reach(mesh, a, b, lon, lat):
    """The distance (degrees of latitude) from each point to the nearest of the edges ``a``-``b``."""
    cos = np.cos(np.deg2rad(lat))[:, None]
    ax, ay = _wrap(mesh.nodes_lon[a] - lon[:, None]) * cos, mesh.nodes_lat[a] - lat[:, None]
    bx, by = _wrap(mesh.nodes_lon[b] - lon[:, None]) * cos, mesh.nodes_lat[b] - lat[:, None]
    dx, dy = bx - ax, by - ay
    t = np.clip(-(ax * dx + ay * dy) / (dx * dx + dy * dy), 0.0, 1.0)
    return np.hypot(ax + t * dx, ay + t * dy).min(axis=1)


def test_random_pushes(mesh):
    """20 000 icebergs anywhere in the water, pushed up to 2.5 cells in any direction.  One that
    ends in the water is not touched.  Any other one stays in the run in a wet cell, not farther
    from its start than the push, or it leaves; it does so where its straight way, followed in 400
    parts, comes to an open edge first, and only with an open edge within the length of its push.

    Mutants, each red: -2 read as -1 (nobody leaves); no -1 (bergs leave over land)."""
    sides, rng, n = mesh.sides, np.random.default_rng(5), 20000
    start, w = rng.integers(0, sides.n_wet, n), rng.dirichlet(np.ones(4), n)
    x, y = mesh.nodes_lon[mesh.elem_nodes[start]], mesh.nodes_lat[mesh.elem_nodes[start]]
    x = x[:, :1] + _wrap(x - x[:, :1])
    lon, lat = _wrap((w * x).sum(axis=1)), (w * y).sum(axis=1)
    cos = np.cos(np.deg2rad(lat))
    far = 2.5 * np.hypot(np.ptp(x, axis=1) * cos, np.ptp(y, axis=1)) * rng.random(n)
    angle = rng.uniform(0.0, 2.0 * np.pi, n)
    dx, dy = far * np.cos(angle), far * np.sin(angle)
    state, held, slid = _push(mesh, lon, lat, dx * M / HOUR, dy * M / HOUR,
                              neighbors=water_neighbors(mesh))

    # what the straight way comes to first: 1 land, 2 an open edge, 3 cannot tell
    ids = sides.cell_sides[:sides.n_wet]
    lone = np.bincount(ids.ravel(), minlength=sides.n_sides)[ids] == 1
    closed = sides.closed_sides[ids].any(axis=1)
    open_ = (lone & ~sides.closed_sides[ids]).any(axis=1)
    met, cell = np.zeros(n, int), _find(mesh, lon, lat)[0]
    for share in np.linspace(0.0, 1.0, 401)[1:]:
        e, wet = _find(mesh, _wrap(lon + share * dx / cos), lat + share * dy)
        new = (met == 0) & ~wet
        met[new] = np.where(e >= 0, 1, np.where(closed[cell], np.where(open_[cell], 3, 1), 2))[new]
        cell = np.where(wet, e, cell)
    stopped, gone = ~wet, state.status == S.OUTSIDE
    assert not (held | slid | gone)[~stopped].any()
    assert (held + slid + gone)[stopped].tolist() == [1] * int(stopped.sum())
    assert gone[stopped & (met == 2)].all() and stopped.sum() > 500
    assert _find(mesh, state.lon, state.lat)[1].all()
    assert (state.failure_reason[gone] == R.OUT_OF_BOUNDS).all()
    way = np.hypot(_wrap(state.lon - lon) * cos, state.lat - lat)
    assert (way[stopped] <= far[stopped] + 1.5 * OFF_EDGE_M / M).all()
    assert slid.sum() > 100
    if open_.any():
        cells, places = np.nonzero(lone & ~sides.closed_sides[ids])
        first = np.array([EDGES[side][0] for side in "WESN"])[places]
        near = _reach(mesh, mesh.elem_nodes[cells, first], mesh.elem_nodes[cells, (first + 1) % 4],
                      lon[gone], lat[gone])
        assert (near <= 1.03 * far[gone]).all()          # 1.03: the cosine changes along the way
        assert (met == 2).sum() > 100 and (gone & (met == 1)).any()      # some slide to the edge
    else:
        assert not gone.any()


# ---------------------------------------------------------------------------
# by hand
# ---------------------------------------------------------------------------

def _shore(land=()):
    """Water from 52 to 48.5 W and from 67 to 63 S in cells of 0.5 degrees, a coast in the east and
    open borders on the other sides; ``land``: more dry cells."""
    wet = np.ones((9, 10))
    wet[:, 8:] = 0.0
    if land:
        wet[land] = 0.0
    return _box(wet, west=-52.0, south=-67.0, step=(0.5, 0.5))


def _off_shore(metres, lat):
    return -48.5 - metres / (M * np.cos(np.deg2rad(lat)))


def test_slide_by_hand():
    """A push of (0.2, 0.1) m/s for an hour onto the coast at 48.5 W: what is left is the way of
    360 m to the north, at the distance from the coast the berg had, or 0.01 m where it had less.

    Mutant: the dry cells not closed to icebergs -> red (it drifts over the land)."""
    mesh, lat = _shore(), np.array([-65.1, -65.1])
    lon = np.array([_off_shore(300.0, lat[0]), _off_shore(0.001, lat[1])])
    state, held, slid = _push(mesh, lon, lat, 0.2, 0.1)
    assert held.tolist() == [0, 0] and slid.tolist() == [1, 1] and _pairs(state) == [BERG] * 2
    off = (-48.5 - state.lon) * M * np.cos(np.deg2rad(lat))
    np.testing.assert_allclose(off, [300.0, 0.01], rtol=0, atol=1e-6)
    np.testing.assert_allclose((state.lat - lat) * M, 360.0, rtol=0, atol=1e-6)
    np.testing.assert_allclose(state.v, 0.1, rtol=1e-9)
    np.testing.assert_allclose(state.u, [0.0, -0.009 / HOUR], rtol=0, atol=1e-9)


def test_corner():
    """With land north of 64 S too, a berg 200 m south of it and 300 m west of the coast is pushed
    into the corner: it goes north along the coast up to 0.01 m from the second side, in the next
    step east along that one, and then it rests.  Pushed straight onto a coast it rests at once.

    Mutants, each red: the dry cells not closed to icebergs; the slide up to the second side and
    not 0.01 m less."""
    mesh = _shore(land=np.s_[7:, :])
    lat = -64.0 - 200.0 / M
    lon = _off_shore(300.0, lat)
    cos = np.cos(np.deg2rad(lat))
    at, seen = (lon, lat), []
    for _ in range(3):
        state, held, slid = _push(mesh, *at, 0.2, 0.1)
        at = state.lon[0], state.lat[0]
        seen.append((int(held[0]), int(slid[0]), (-48.5 - at[0]) * M * cos, (-64.0 - at[1]) * M))
        assert _pairs(state) == [BERG]
    np.testing.assert_allclose(seen, [(0, 1, 300.0, 0.01), (0, 1, 0.01, 0.01), (1, 0, 0.01, 0.01)],
                               rtol=0, atol=1e-5)
    assert (state.u[0], state.v[0]) == (0.0, 0.0)
    state, held, slid = _push(mesh, lon, -65.1, 0.2, 0.0)
    assert (held[0], slid[0]) == (1, 0) and (state.lon[0], state.lat[0]) == (lon, -65.1)


def test_open_edge_by_hand():
    """Four bergs beside the open border at 63 S and the coast: one
    pushed over the border, one that comes to the coast first and slides over the border, one that
    slides and stays 40 m inside, one released on land.  Those that leave are ``OUTSIDE``
    (``OUT_OF_BOUNDS``) where the step began, with the velocity of the step, neither held nor slid.

    Mutants, each red: -2 read as -1; the slide not looked at for an open edge."""
    mesh = _shore()
    north = -63.0
    lat = np.array([north - 100.0 / M, north - 200.0 / M, north - 400.0 / M, -65.1])
    lon = np.array([-50.1, _off_shore(300.0, lat[1]), _off_shore(300.0, lat[2]), -48.4])
    state, held, slid = _push(mesh, lon, lat, 0.2, 0.1, first=True)
    assert _pairs(state) == [GONE, GONE, BERG, GONE]
    assert held.tolist() == [0] * 4 and slid.tolist() == [0, 0, 1, 0]
    np.testing.assert_array_equal(state.lon[[0, 1, 3]], lon[[0, 1, 3]])
    np.testing.assert_array_equal(state.lat[[0, 1, 3]], lat[[0, 1, 3]])
    np.testing.assert_array_equal([state.u[[0, 1, 3]], state.v[[0, 1, 3]]], [[0.2] * 3, [0.1] * 3])
    np.testing.assert_allclose((north - state.lat[2]) * M, 40.0, rtol=0, atol=1e-6)


def _middle(mesh, e, edge=None):
    """The centre of a cell, or the middle of one of its edges."""
    nodes = mesh.elem_nodes[e] if edge is None else mesh.elem_nodes[e][[edge, (edge + 1) % 4]]
    lon = mesh.nodes_lon[nodes]
    return np.array([lon[0] + _wrap(lon - lon[0]).mean(), mesh.nodes_lat[nodes].mean()])


def _slide_into(mesh, a, b, edge):
    """Push a berg from the centre of cell ``a`` towards that of ``b`` and against the closed
    ``edge`` of ``a``: it must come to rest in ``b`` where the part along that edge leads."""
    start = _middle(mesh, a)
    scale = np.array([np.cos(np.deg2rad(start[1])), 1.0])
    vector = lambda p: _wrap(p - start) * scale                         # degrees of latitude
    nodes = mesh.elem_nodes[a][[edge, (edge + 1) % 4]]
    ends = [vector(np.array([mesh.nodes_lon[n], mesh.nodes_lat[n]])) for n in nodes]
    along = (ends[1] - ends[0]) / np.hypot(*(ends[1] - ends[0]))
    push = vector(_middle(mesh, b)) + 3.0 * vector(_middle(mesh, a, edge))
    state, held, slid = _push(mesh, *start, *(push * M / HOUR))
    assert (held[0], slid[0]) == (0, 1) and _pairs(state) == [BERG]
    end = np.array([state.lon[0], state.lat[0]])
    np.testing.assert_allclose(vector(end), (push @ along) * along, rtol=0, atol=1e-9)
    assert _find(mesh, end[:1], end[1:])[0][0] == b


@pytest.mark.parametrize("fold", ["T", "F"])
def test_over_the_seam(fold):
    """A coast along a whole row: a slide goes on from the last column into the first and back."""
    mesh = _orca(fold, [(3, i) for i in range(NC + 2)])
    cell = {tuple(p): e for e, p in enumerate(_ji(mesh)[:mesh.sides.n_wet].tolist())}
    last, first = cell[4, NC], cell[4, 1]
    assert water_neighbors(mesh)[last].tolist()[:2] == [-1, first]
    _slide_into(mesh, last, first, EDGES["S"][0])
    _slide_into(mesh, first, last, EDGES["S"][0])


@pytest.mark.parametrize("fold", ["T", "F"])
def test_over_the_fold(fold):
    """A coast that crosses the fold: behind it the axes of the cells are turned round, so the
    land lies west of the first cell and east of the next.

    Mutant: the order of the edges (W, E, S, N) -> red."""
    south, east, north, west = (EDGES[k][0] for k in "SENW")
    plain = _orca(fold)
    beside, ji = build_elem_neighbors(plain), _ji(plain)
    wet = np.arange(plain.sides.n_wet)
    over = [a for a in wet if beside[a, north] >= 0 and beside[beside[a, north], north] == a
            and (beside[[a, beside[a, north]]] < plain.sides.n_wet).all()
            and (beside[[a, beside[a, north]]] >= 0).all()]
    assert len(over) > 5
    a = over[len(over) // 3]
    b = beside[a, north]
    mesh = _orca(fold, [ji[beside[a, west]], ji[beside[b, east]]])
    cell = {tuple(p): e for e, p in enumerate(_ji(mesh)[:mesh.sides.n_wet].tolist())}
    a, b = cell[tuple(ji[a])], cell[tuple(ji[b])]
    assert water_neighbors(mesh)[a, west] == water_neighbors(mesh)[b, east] == -1
    _slide_into(mesh, a, b, west)
    _slide_into(mesh, b, a, east)


def test_land_faces_between_wet_cells():
    """Beside the pivot of a T fold two wet cells lie side by side with land faces between them.
    A way from one towards the other is no way: it is bent along the face.

    Mutant: no -1 between wet cells -> red (the berg comes to the other cell)."""
    mesh = _orca("T")
    beside, table = build_elem_neighbors(mesh)[:mesh.sides.n_wet], water_neighbors(mesh)
    walls = np.argwhere((beside >= 0) & (beside < mesh.sides.n_wet)
                        & (table[:mesh.sides.n_wet] == -1))
    assert len(walls) >= 2
    closed = shelf_elements(mesh)
    for a, edge in walls:
        start, face = _middle(mesh, a), _middle(mesh, a, edge)
        cos = np.cos(np.deg2rad(start[1]))
        u, v = 1.5 * _wrap(face - start) * (cos, 1.0) * M / HOUR
        args = (*(np.array([p]) for p in (*start, a, u, v)), HOUR, mesh.elem_nodes, mesh.nodes_lon,
                mesh.nodes_lat)
        for neighbors, end in ((table, a), (build_elem_neighbors(mesh), beside[a, edge])):
            lon, lat, *_ = slide_along_edge(*args, neighbors, closed)
            assert _find(mesh, lon, lat)[0][0] == end
