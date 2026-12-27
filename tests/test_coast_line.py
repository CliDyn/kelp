"""A step over land (``kelp.engine.coast.stopped_on_the_way``): the straight line of a step, the
edges that end the water, and the way round them.

The expected answers come from geometry worked out by hand, or from the line looked at in 400
points.  The meshes: boxes of quadrilaterals or triangles with cells of land, a HEALPix patch, and
the grids of ``tests/test_side_coast.py`` with the velocity on the cell sides (a seam, both north
folds, open borders, tiles with different axes).

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kelp.core.config import MeshConfig, ModeConfig
from kelp.core.mesh import (Mesh, build_elem_neighbors, build_node_to_elems, build_search,
                            find_containing_elements, find_nearest_nodes)
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import make_state
from kelp.engine import coast
from kelp.engine.coast import (COAST, FREE, OPEN, coast_distance, crossed_land, shelf_elements,
                               stopped_on_the_way, water_neighbors)
from kelp.readers.nemo._mesh import build_nemo_cgrid_mesh
from tests import _iceberg_case as ic
from tests.test_side_coast import _orca, _shore, _wrap
from tests.test_side_coast import mesh as side_mesh  # noqa: F401  (the four C-grids)

KINDS = ["quadrilaterals", "triangles"]
H = 0.5


def water(wet, kind, *, west=0.0, south=30.0):
    """A node mesh with cells of ``H`` degrees where ``wet`` ``[row, column]`` is True."""
    wet = np.asarray(wet, bool)
    ny, nx = wet.shape
    j, i = np.nonzero(wet)
    a = j * (nx + 1) + i
    b, c, d = a + 1, a + nx + 2, a + nx + 1
    elems = (np.stack([a, b, c, d], axis=1) if kind == KINDS[0]
             else np.stack([a, b, c, a, c, d], axis=1).reshape(-1, 3))
    used, elems = np.unique(elems, return_inverse=True)
    elems = elems.reshape(-1, 4 if kind == KINDS[0] else 3).astype(np.int32)
    lon, lat = west + H * (used % (nx + 1)), south + H * (used // (nx + 1))
    n2e, count = build_node_to_elems(used.size, elems)
    mesh = Mesh(name="box", nodes_lon=lon, nodes_lat=lat, depth=np.full(used.size, 50.0),
                elem_nodes=elems, elem_center_lon=lon[elems].mean(axis=1),
                elem_center_lat=lat[elems].mean(axis=1), node_to_elems=n2e,
                node_to_elems_count=count)
    build_search(mesh)
    return mesh


def closed_of(mesh):
    closed = shelf_elements(mesh)
    return np.zeros(mesh.n_elements, bool) if closed is None else closed


def find(mesh, lon, lat):
    e, ok = find_containing_elements(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat))
    return np.where(ok, e, -1)


def ask(mesh, a, b, *, elem0=None, neighbors=None):
    """The answers for the lines from the points ``a`` to the points ``b``."""
    (lon0, lat0), (lon1, lat1) = (np.array(np.atleast_2d(p), float).T.copy() for p in (a, b))
    return stopped_on_the_way(
        mesh, lon0, lat0, lon1, lat1, find(mesh, lon0, lat0) if elem0 is None else elem0,
        neighbors=water_neighbors(mesh) if neighbors is None else neighbors, closed=closed_of(mesh))


# ---------------------------------------------------------------------------
# by hand
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS)
def test_strip_and_island(kind):
    """A strip of land one cell wide that ends at 36 N, and a line of 0.7 degrees across it.  The
    way over its tip is 2.1 and 1.55 times as long for lines 0.5 and 0.3 degrees south of the
    tip, 1.1 times for one 0.1 degrees south.  An island of one cell: from end to end over one of
    its corners 1.57 times the line for one of 0.6 degrees through its middle, 1.26 times and less
    for longer ones.

    Mutants, each red: no way round; ``WAY_ROUND`` 3."""
    wet = np.ones((20, 20), bool)
    wet[:12, 9] = False
    south = np.array([3.0, 1.0, 0.5, 0.3, 0.1])
    ends = [np.column_stack([np.full(5, x), 36.0 - south]) for x in (4.4, 5.1)]
    mesh = water(wet, kind)
    assert ask(mesh, *ends).tolist() == ask(mesh, *ends[::-1]).tolist() == [COAST] * 4 + [FREE]
    wet[:] = True
    wet[10, 9] = False
    half = np.array([0.6, 0.9, 1.5, 3.0]) / 2
    ends = [np.column_stack([4.75 + s * half, np.full(4, 35.25)]) for s in (-1, 1)]
    mesh = water(wet, kind)
    assert ask(mesh, *ends).tolist() == ask(mesh, *ends[::-1]).tolist() == [COAST] + [FREE] * 3


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("cells", [1, 4])
def test_the_widest_island_that_is_passed(kind, cells):
    """The numbers of the documentation, on the equator: a line over the middle of a square island
    is stopped up to 1.115 times its width (the island is 0.90 times as wide), however many cells
    it has.  There every edge round it has a point within 1.5 times the line, but the way round it
    is 1.8 times as long: the ellipse is the rule, not the length of the way.

    Mutant: ``WAY_ROUND`` 1.4 or 1.6 -> red."""
    wet = np.ones((24, 24), bool)
    wet[10:10 + cells, 10:10 + cells] = False
    side, mid = cells * H, (10 + cells / 2) * H
    mesh = water(wet, kind, south=-mid)
    half = np.array([1.02, 1.11, 1.12, 1.5]) * side / 2
    ends = [np.column_stack([mid + s * half, np.zeros(4)]) for s in (-1, 1)]
    assert ask(mesh, *ends).tolist() == [COAST, COAST, FREE, FREE]
    way = side + 2.0 * np.hypot(half[2] - side / 2, side / 2)
    assert 1.78 < way / (2 * half[2]) < 1.81


@pytest.mark.parametrize("kind", KINDS)
def test_lengths_are_those_of_the_sphere(kind):
    """At 60 N a degree of longitude is half as long: the way over the tip, 0.3 degrees to the
    north, is 2.1 times the line; in degrees it would be 1.4 times.

    Mutant: no cosine in the way round -> red."""
    wet = np.ones((20, 20), bool)
    wet[:10, 9] = False
    assert ask(water(wet, kind, south=55.3), [4.4, 60.0], [5.1, 60.0]).tolist() == [COAST]


@pytest.mark.parametrize("kind", KINDS)
def test_vertices_and_edges(kind):
    """Lines through a vertex in the water, along edges, and exactly over the corner of a cell of
    land are free, and it does not matter which of the two elements at an edge a line starts in:
    neither for one that stays in the water nor for one over land."""
    wet = np.ones((12, 12), bool)
    wet[4, 6] = False                                  # 3 to 3.5 E, 32 to 32.5 N
    mesh = water(wet, kind)
    a = [[1.2, 33.8], [1.0, 34.0], [1.5, 31.2], [2.75, 32.25], [2.75, 32.25]]
    b = [[1.8, 34.2], [2.5, 34.0], [1.5, 33.3], [3.25, 32.75], [3.25, 31.75]]
    assert ask(mesh, a, b).tolist() == [FREE] * 5
    start = np.array([[2.5, 32.3], [2.5, 32.3]])
    ends = np.array([[3.7, 32.25], [3.55, 32.25]])     # 1.2 degrees: a way round; 1.05: too
    wall = wet.copy()
    wall[:8, 6] = False
    for m, want in ((mesh, FREE), (water(wall, kind), COAST)):
        for side in (-1e-7, 1e-7):
            elem0 = find(m, start[:, 0] + side, start[:, 1])
            assert ask(m, start, ends, elem0=elem0).tolist() == [want] * 2


@pytest.mark.parametrize("kind", KINDS)
def test_not_followed_to_the_end(kind):
    """Behind a wall through the whole mesh a line of 10 cells is stopped, and so is one that comes
    to it after 256 elements, from either end; without the wall that line is free.  A line with
    more than 4096 elements to look at for a way round on both sides is let go, and so is one
    without a start element.  With a small basin on one side of the wall the search ends there,
    whichever end lies in it.

    Mutants, each red: a line not followed to its end is free; the search from the start alone; a
    full list of elements read as "no way"."""
    wall = np.ones((3, 340), bool)
    for wet, want in ((True, FREE), (False, COAST)):
        wall[:, 320] = wet
        mesh = water(wall, kind)
        ends = [[157.6, 30.7], [5.1, 30.7]], [[162.6, 30.8]] * 2
        assert ask(mesh, *ends).tolist() == ask(mesh, *ends[::-1]).tolist() == [want] * 2
    assert ask(mesh, [157.6, 30.7], [162.6, 30.8], elem0=np.array([-1])).tolist() == [FREE]
    wall = np.ones((120, 120), bool)
    wall[:, 60] = False
    mesh = water(wall, kind, south=-30.0)
    ends = [[27.6, 0.2], [2.6, 0.2]], [[32.6, 0.3], [57.6, 0.3]]
    assert ask(mesh, *ends).tolist() == ask(mesh, *ends[::-1]).tolist() == [COAST, FREE]
    wall[:, 65:] = False
    wall[55:65, 61:65] = True
    mesh = water(wall, kind, south=-30.0)
    ends = [2.6, 0.2], [32.1, 0.3]
    assert ask(mesh, *ends).tolist() == ask(mesh, *ends[::-1]).tolist() == [COAST]


def test_healpix_pixel(tmp_path):
    """One dry pixel is a hole two elements wide: a line across it, 2.6 pixels
    long, is stopped, one beside it is free."""
    from kelp.readers.healpix import HealpixReader
    cells, lon, lat = ic._healpix_patch(6.0)
    dry = int(np.argmin(np.hypot(lon - ic.LON0, lat - ic.LAT0)))
    sea = ic.ocean(tmp_path, "healpix", days=[0.0, 1.0], half=6.0, three_d=False,
                   bed=lambda x, y: np.where((x == lon[dry]) & (y == lat[dry]), 0.0, 400.0))
    mesh = HealpixReader.load_mesh(MeshConfig(meshpath=str(sea.mesh), type="healpix"),
                                   mode_cfg=ModeConfig(var_u="u", var_v="v"))
    at = lon[dry], lat[dry]
    assert find(mesh, *(np.array([p]) for p in at))[0] == -1
    size = np.sqrt(4.0 * np.pi / 12.0) / ic.NSIDE * 180.0 / np.pi      # the side of a pixel, deg
    c = np.cos(np.deg2rad(at[1]))
    across = 1.3 * size * np.array([1.0 / c, 0.0])
    aside = np.array([0.0, 3.0 * size])
    ends = [np.array([at + s * across, at + s * across + aside]) for s in (-1, 1)]
    assert (find(mesh, *np.concatenate(ends).T) >= 0).all()
    assert ask(mesh, *ends).tolist() == [COAST, FREE]


# ---------------------------------------------------------------------------
# velocities on the cell sides: walls, open borders, seam and folds
# ---------------------------------------------------------------------------

def test_wall_between_wet_cells():
    """A row of closed sides between two basins stops a line although no cell of land lies there.

    Mutant: the plain table of the neighbours -> free (asked for here too)."""
    mesh = _shore()
    ids = mesh.sides.cell_sides[:mesh.sides.n_wet]
    west = mesh.elem_center_lon[:mesh.sides.n_wet] < -50.5
    shared = np.intersect1d(ids[west], ids[~west])
    closed = mesh.sides.closed_sides.copy()
    closed[shared] = True
    mesh.sides = dataclasses.replace(mesh.sides, closed_sides=closed)
    a, b = [-50.6, -65.1], [-50.4, -65.1]
    assert ask(mesh, a, b).tolist() == ask(mesh, b, a).tolist() == [COAST]
    assert ask(mesh, a, b, neighbors=build_elem_neighbors(mesh)).tolist() == [FREE]


def test_open_edge_first():
    """Three quarters of a long ring of water round a gap that no cell covers: a line over
    the gap meets an open edge first; with land as the innermost row of cells it meets a coast.

    Mutant: ``OPEN`` returned as ``COAST`` -> red."""
    turn, r = np.meshgrid(np.deg2rad(np.linspace(0.0, 270.0, 28)), np.linspace(2.0, 5.0, 7),
                          indexing="ij")
    wet = np.ones(r.shape)
    ends = [-3.2, 0.1], [3.2, 0.1]
    for inner, want in ((1.0, OPEN), (0.0, COAST)):
        wet[:, 1] = inner
        mesh = build_nemo_cgrid_mesh(r * np.cos(turn), 3.0 * r * np.sin(turn), wet)
        build_search(mesh)
        assert (find(mesh, *np.array(ends).T) >= 0).all()
        assert ask(mesh, *ends).tolist() == ask(mesh, *ends[::-1]).tolist() == [want]
    mesh = _shore()                                    # an end in no water: what the line met
    assert ask(mesh, [[-50.1, -63.2], [-48.7, -65.1]],
               [[-50.1, -62.5], [-48.2, -65.1]]).tolist() == [OPEN, COAST]


def lines(mesh, n, seed, far=2.5):
    """``n`` random lines up to ``far`` cells long that start and end in the water."""
    rng, wet = np.random.default_rng(seed), np.flatnonzero(~closed_of(mesh))
    start = wet[rng.integers(0, wet.size, n)]
    nodes = mesh.elem_nodes[start]
    w = rng.dirichlet(np.ones(nodes.shape[1]), n)
    x, y = mesh.nodes_lon[nodes], mesh.nodes_lat[nodes]
    x = x[:, :1] + _wrap(x - x[:, :1])
    lon, lat = _wrap((w * x).sum(axis=1)), (w * y).sum(axis=1)
    way = far * rng.random(n) * np.hypot(np.ptp(x, axis=1), np.ptp(y, axis=1))
    turn = rng.uniform(0.0, 2.0 * np.pi, n)
    a = np.column_stack([lon, lat])
    b = np.column_stack([_wrap(lon + way * np.cos(turn)), lat + way * np.sin(turn)])
    e = find(mesh, *b.T.copy())
    keep = (e >= 0) & ~closed_of(mesh)[e]
    return a[keep], b[keep]


def leaves_the_water(mesh, a, b, parts=400):
    """Whether one of ``parts`` points on each line lies in no element, or in a closed one."""
    out, closed = np.zeros(len(a), bool), closed_of(mesh)
    d = np.column_stack([_wrap(b[:, 0] - a[:, 0]), b[:, 1] - a[:, 1]])
    for share in np.linspace(0.0, 1.0, parts + 1):
        p = a + share * d
        e = find(mesh, _wrap(p[:, 0]), p[:, 1].copy())
        out |= (e < 0) | closed[e]
    return out


def check_random_lines(mesh, *, walls=False):
    a, b = lines(mesh, 20000, 3)
    there, back = ask(mesh, a, b), ask(mesh, b, a)
    np.testing.assert_array_equal(there != FREE, back != FREE)
    dry = leaves_the_water(mesh, a, b)
    e = find(mesh, *a.T.copy())
    met = coast._met(*a.T.copy(), *b.T.copy(), e, mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat,
                     water_neighbors(mesh), closed_of(mesh))
    assert (met[dry] != FREE).all()                    # every line over land is seen
    left = (there != FREE) & ~dry                      # over a corner of land, less than 1/400
    assert left.sum() < 60
    if not walls:                                      # none in the water is stopped
        assert leaves_the_water(mesh, a[left], b[left], 400000).all()
    return there, dry


@pytest.mark.heavy
@pytest.mark.parametrize("kind", KINDS)
def test_random_lines(kind):
    """20 000 lines among 60 cells of land: start and end exchanged give the same, every line over
    land is seen and no line in the water is stopped.

    Mutants, each red: no way round for lines from west to east only; the turn of an element taken
    the other way."""
    wet = np.random.default_rng(0).random((20, 20)) > 0.15
    there, dry = check_random_lines(water(wet, kind, west=175.0))      # across 180 E
    assert (there == COAST).sum() > 100 and not (there == OPEN).any()
    assert (dry & (there == FREE)).sum() > 100


@pytest.mark.heavy
def test_random_lines_on_sides(side_mesh):  # noqa: F811
    """The same across the seam, both folds, the open borders and the joints of the tiles.  Beside
    the pivots of a T fold lie walls between wet cells, which the points on a line do not show.

    Mutant: no neighbour behind the fold -> red (lines in the water are stopped)."""
    walls = (build_elem_neighbors(side_mesh)[:side_mesh.sides.n_wet] >= 0) & (
        water_neighbors(side_mesh)[:side_mesh.sides.n_wet] == -1)
    dry_cell = build_elem_neighbors(side_mesh)[:side_mesh.sides.n_wet] >= side_mesh.sides.n_wet
    check_random_lines(side_mesh, walls=bool((walls & ~dry_cell).any()))


@pytest.mark.parametrize("fold", ["T", "F"])
def test_free_across_seam_and_fold(fold):
    """In open water the lines over the seam and the fold are free, but for a few over the small
    holes of the F grid beside its pivots.

    Mutant: no neighbour behind the fold -> red."""
    mesh = _orca(fold)
    a, b = lines(mesh, 20000, 5)
    stopped = ask(mesh, a, b) != FREE
    assert stopped.sum() < 5 and leaves_the_water(mesh, a[stopped], b[stopped]).all()


# ---------------------------------------------------------------------------
# the particles of a step
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", KINDS + ["sides"])
def test_the_distance_changes_no_answer(kind):
    """With the distances of the nodes from the land and without (0) the same particles are stopped,
    whether their nearest node is known, unknown (-1) or any other one; with them most particles
    are not looked at.  Only the particles mobile before and after are.

    Mutants, each red: the length of the step left out; the distance from the node left out."""
    if kind == "sides":
        mesh = _orca("F", [(4, 1), (5, 24), (3, 9), (3, 10), (6, 12)])
    else:
        wet = np.ones((60, 60), bool)
        wet[10:40, 30] = wet[45, 5:30] = wet[50, 50] = False
        mesh = water(wet, kind)
    a, b = lines(mesh, 40000, 7, far=1.5)
    table = {"neighbors": water_neighbors(mesh), "closed": closed_of(mesh)}
    distance = coast_distance(mesh, **table)
    n, rng = len(a), np.random.default_rng(1)
    before = make_state(*a.T.copy())
    after = before.replace(lon=b[:, 0].copy(), lat=b[:, 1].copy())
    nearest = find_nearest_nodes(mesh, before.lon, before.lat)
    want = crossed_land(before, after, mesh, distance=np.zeros(mesh.n_nodes), **table)
    np.testing.assert_array_equal(want, ask(mesh, a, b))
    assert (want == COAST).sum() > 30
    for nodes in (nearest, np.full(n, -1), rng.integers(0, mesh.n_nodes, n)):
        got = crossed_land(before.replace(nearest_node=nodes), after, mesh, distance=distance,
                           **table)
        np.testing.assert_array_equal(got, want)
    looked = coast._may_meet(np.ones(n, bool), before.lon, before.lat, after.lon, after.lat,
                             nearest, mesh.nodes_lon, mesh.nodes_lat, distance)
    assert 0.001 < looked.mean() < (0.9 if kind == "sides" else 0.35)
    still = np.where(np.arange(n) % 2, S.ALIVE, S.BEACHED).astype(np.int32)
    for one, two in ((still, before.status), (before.status, still)):
        got = crossed_land(before.replace(status=one), after.replace(status=two), mesh,
                           distance=distance, **table)
        np.testing.assert_array_equal(got, np.where(still == S.ALIVE, want, FREE))


def test_no_land_at_all():
    """Without a mobile particle, and where no line meets land, there is nothing to say."""
    mesh = water(np.ones((6, 6), bool), KINDS[0])
    table = {"neighbors": water_neighbors(mesh), "closed": closed_of(mesh)}
    distance = coast_distance(mesh, **table)
    before = make_state([1.4], [31.4])
    after = before.replace(lon=np.array([1.6]))
    assert crossed_land(before, after, mesh, distance=distance, **table) is None
    assert crossed_land(before, after, mesh, distance=0 * distance, **table) is None
