"""The bed of the cell that holds a particle (``kelp.numerics.bed``): where it comes from, which one
counts on an edge, and that a particle on it is in the water.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
import time
import tracemalloc
from types import SimpleNamespace

import numpy as np
import pytest

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.mesh import (Mesh, build_elem_neighbors, build_node_to_elems, build_search,
                            find_containing_elements, find_containing_elements_walk,
                            find_nearest_nodes)
from kelp.numerics.integrators import euler_step
from kelp.numerics.vertical import find_layer
from tests._bed_case import LEVELS, run_case, stair

#: beside the step from 40 to 20 m at 0.2 E, in the shallow cells; the nearest node lies on the step
BESIDE = [0.21, 0.17]


def _ask(mesh, lon, lat, **kw):
    """``beds_at`` for points in the mesh."""
    from kelp.numerics.bed import bed_of, beds_at
    lon, lat = np.atleast_1d(np.asarray(lon, float)), np.atleast_1d(np.asarray(lat, float))
    beds, cells = beds_at(mesh, bed_of(mesh), lon, lat, find_nearest_nodes(mesh, lon, lat),
                          np.ones(lon.size, dtype=bool), **kw)
    assert beds.dtype == np.float64 and cells.dtype == np.int32
    return beds, cells


def _mixed(pad):
    """Two quads and two triangles, 0-3 E, 0-1 N; the triangles are padded with -1 or with their
    first node.  The last node is the shallowest one and belongs to the last triangle only."""
    lon = np.array([0, 1, 2, 0, 1, 2, 3, 3], dtype=float)
    lat = np.array([0, 0, 0, 1, 1, 1, 0, 1], dtype=float)
    elem = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [2, 6, 5, -1], [6, 7, 5, -1]], dtype=np.int32)
    n2e, count = build_node_to_elems(lon.size, elem)
    if pad == "first":
        elem[2:, 3] = elem[2:, 0]
    mesh = Mesh(name="mixed", nodes_lon=lon, nodes_lat=lat,
                depth=np.array([60.0, 60, 40, 60, 60, 40, 30, 5]), elem_nodes=elem,
                elem_center_lon=np.array([0.5, 1.5, 7 / 3, 8 / 3]),
                elem_center_lat=np.array([0.5, 0.5, 1 / 3, 2 / 3]),
                node_to_elems=n2e, node_to_elems_count=count, sigma=LEVELS)
    build_search(mesh)
    return mesh


# ---------------------------------------------------------------------------
# where it comes from
# ---------------------------------------------------------------------------

def test_the_bed_of_the_element_not_of_the_node():
    """Mutant: the depth of the nearest node."""
    s = stair([40.0, 40.0, 20.0, 20.0], layout="element")
    near = find_nearest_nodes(s.mesh, *np.array(BESIDE)[:, None])
    assert s.mesh.depth[near] == 40.0
    beds, cells = _ask(s.mesh, *BESIDE)
    np.testing.assert_array_equal(beds, np.nextafter(20.0, 0.0))
    np.testing.assert_array_equal(s.bed[cells], 20.0)


@pytest.mark.parametrize("pad", ["-1", "first"])
def test_without_elem_bed_the_shallowest_node(pad):
    """Mutants: the mean of the nodes; the padding -1 read as the last node, 5 m deep."""
    from kelp.numerics.bed import bed_of
    bed = bed_of(_mixed(pad))
    assert not bed.of_node and bed.depth.dtype == np.float64
    np.testing.assert_array_equal(bed.depth, np.nextafter([60.0, 40.0, 30.0, 5.0], 0.0))
    s = stair([40.0, 40.0, 20.0, 20.0], layout="element", elem_bed=False)
    np.testing.assert_array_equal(
        bed_of(s.mesh).depth, np.nextafter(s.mesh.depth[s.mesh.elem_nodes].min(axis=1), 0.0))


def test_healpix_the_pixel_is_the_cell():
    """The pixels of a ``dual`` mesh are its nodes: the bed is that of the nearest pixel, as the
    store has it.  The ``pixel`` mesh has its pixels as elements and is not marked.

    Mutants: the mark left out in the reader; ``nextafter`` for pixels too."""
    hp = pytest.importorskip("healpy")
    from kelp.numerics.bed import bed_of, beds_at
    from kelp.readers.healpix import build_healpix_dual_mesh, build_healpix_pixel_mesh
    rng = np.random.default_rng(3)
    depth = rng.choice(LEVELS[1:], 12 * 8 * 8)
    mesh = build_healpix_dual_mesh(8, depth=depth, z_levels=LEVELS)
    bed = bed_of(mesh)
    assert bed.of_node
    lon, lat = rng.uniform(-180, 180, 500), rng.uniform(-60, 60, 500)
    centres = np.array(hp.pix2vec(8, np.arange(depth.size), nest=True))
    nearest = (hp.ang2vec(lon, lat, lonlat=True) @ centres).argmax(axis=1)
    near = find_nearest_nodes(mesh, lon, lat)
    mask = np.arange(500) > 0
    beds, cells = beds_at(mesh, bed, lon, lat, near, mask, z=np.full(500, 1e3))
    np.testing.assert_array_equal(beds, np.where(mask, depth[nearest], np.inf))
    np.testing.assert_array_equal(cells, np.where(mask, near, -1))
    # a particle that has no nearest node yet has no cell
    beds, cells = beds_at(mesh, bed, lon, lat, np.full(500, -1), mask)
    assert np.isinf(beds).all() and (cells == -1).all()
    assert "node_is_cell" not in build_healpix_pixel_mesh(8).metadata


def test_no_bed_on_sigma_and_on_cell_sides():
    """Nor where the mesh has no levels.  Mutants: each of the three conditions left out."""
    from kelp.numerics.bed import bed_of
    mesh = stair([40.0, 20.0], layout="node").mesh
    assert bed_of(mesh) is not None
    mesh.sides = SimpleNamespace()
    assert bed_of(mesh) is None
    mesh.sides, mesh.vertical_coord = None, "sigma"
    assert bed_of(mesh) is None
    mesh.vertical_coord, mesh.sigma = "zlevel", np.zeros(0)
    assert bed_of(mesh) is None


def test_the_levels_cut_off_do_not_count():
    """``mode.max_levels`` keeps the upper levels in ``mesh.sigma``; a bed below them in single
    precision still finds its level.  Mutant: ``mesh.sigma`` read for the full table."""
    from kelp.numerics.bed import bed_of
    levels = np.array([0.0, 10.0, 20.0, 1234.56789])
    mesh = stair([1234.56789, 20.0], layout="node", levels=levels).mesh
    mesh.metadata["elem_bed"] = np.float64(np.float32(mesh.metadata["elem_bed"]))
    mesh.metadata["sigma_full"], mesh.sigma = levels, levels[:3]
    np.testing.assert_array_equal(np.unique(bed_of(mesh).depth),
                                  np.nextafter([20.0, 1234.56789], 0.0))


# ---------------------------------------------------------------------------
# the last number above the bed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("walk", [False, True], ids=["local", "walk"])
@pytest.mark.parametrize("layout, how", [("element", "leastsq"), ("element", "barycentric"),
                                         ("node", "barycentric")])
def test_a_particle_on_the_bed_moves_with_the_water(layout, how, walk):
    """Beside a step, where the nearest node is deeper: a step takes the whole 0.1 m/s.

    Mutant: ``nextafter`` left out; the particle reads the layer below, partly rock."""
    s = stair([40.0, 40.0, 20.0, 20.0], layout=layout, walk=walk)
    if walk:
        build_elem_neighbors(s.mesh)
    state = s.seeds(*BESIDE, _ask(s.mesh, *BESIDE)[0])
    after = euler_step(state, s.vel, s.mesh, 60.0, 1.0, uv_interp=how, w_interp="barycentric")
    speed = (after.lon - state.lon) * METERS_PER_DEG_LAT * np.cos(np.deg2rad(BESIDE[1])) / 60.0
    np.testing.assert_allclose(speed, 0.1, rtol=1e-6)


@pytest.mark.parametrize("level", [1234.56789, 1234.56782])
def test_a_bed_in_single_precision(level):
    """The bed in single precision, a little below or above its level: put on the level, so that
    the layer over it is read.  A bed that is really between two levels stays.

    Mutant: the bed not put on the level (with the first one the layer below is read)."""
    levels = np.array([0.0, 1000.0, level, 2000.0])
    s = stair([2000.0, 2000.0, 20.0, 20.0], layout="node", levels=levels)
    shallow = s.bed == 20.0
    del s.mesh.metadata["elem_last_layer"]             # of the beds that are replaced here
    for bed, want in ((np.float64(np.float32(level)), level), (level * (1 - 3e-6),) * 2,
                      (level * (1 + 3e-6),) * 2):
        assert bed != level
        s.mesh.metadata["elem_bed"] = np.where(shallow, bed, 2000.0)
        beds, _cells = _ask(s.mesh, *BESIDE)
        np.testing.assert_array_equal(beds, np.nextafter(want, 0.0))
        if want == level:
            assert find_layer(levels, beds[0], 2000.0) == 1


def test_a_million_partial_cells():
    """Every element with a bed of its own between the levels: below 2 s and 500 MB.

    Mutant: the nearest level found in a table (elements, levels), 1.3 GB."""
    from kelp.numerics.bed import bed_of
    rng = np.random.default_rng(5)
    mesh = stair([40.0, 20.0], layout="node", levels=np.linspace(0.0, 6000.0, 81)).mesh
    declared = rng.uniform(1.0, 6000.0, 1_000_000)
    mesh.metadata["elem_bed"] = kept = declared.copy()
    mesh.metadata["elem_last_layer"] = np.searchsorted(mesh.sigma, declared) - 1
    tracemalloc.start()
    start = time.perf_counter()
    bed = bed_of(mesh).depth
    took, most = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert took < 2.0 and most < 500e6, (took, most)
    np.testing.assert_allclose(bed, declared, rtol=1.1e-6)
    away = np.abs(declared - 75.0 * np.round(declared / 75.0)) > 0.01
    np.testing.assert_array_equal(bed[away], np.nextafter(declared[away], 0.0))
    np.testing.assert_array_equal(declared, kept)       # the metadata are not written to


# ---------------------------------------------------------------------------
# on an edge or a node
# ---------------------------------------------------------------------------

def _touching(mesh, lon, lat):
    """The elements that hold the point, by the barycentric weights of all of them."""
    x, y = mesh.nodes_lon[mesh.elem_nodes], mesh.nodes_lat[mesh.elem_nodes]
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    inside = np.ones(len(x), dtype=bool)
    for a, b in ((0, 1), (1, 2), (2, 0)):
        cross = (x[:, b] - x[:, a]) * (lat - y[:, a]) - (y[:, b] - y[:, a]) * (lon - x[:, a])
        inside &= cross / area >= -1e-9
    return np.flatnonzero(inside)


@pytest.mark.parametrize("lon, lat, n, deepest", [
    (0.2, 0.2, 6, 60.0),                    # a node
    (0.2, 0.17, 2, 40.0),                   # an edge on the step
    (0.2 + 1e-13, 0.17, 2, 40.0),           # the same, some last digits to the side
    (0.15, 0.15, 2, 40.0),                  # the slanting edge within a cell
], ids=["node", "edge", "digits", "diagonal"])
def test_on_an_edge_and_on_a_node_the_deepest_counts(lon, lat, n, deepest):
    """The same number for every element that touches the point, for the one that each search
    finds, and with a depth given.

    Mutants: the bed of the element found; the bounding box of an element taken as its exact
    limit; the neighbours of one node of the element only."""
    s = stair([[40, 40, 20, 20], [40, 40, 20, 20], [40, 60, 10, 20], [40, 40, 20, 20]],
              layout="node")
    want = np.nextafter(deepest, 0.0)
    around = _touching(s.mesh, lon, lat)
    assert around.size == n and s.bed[around].max() == deepest
    build_elem_neighbors(s.mesh)
    at = np.array([lon]), np.array([lat])
    found = [find_containing_elements(s.mesh, *at, find_nearest_nodes(s.mesh, *at))[0][0],
             find_containing_elements_walk(s.mesh, *at, around[-1:].astype(np.int32))[0][0], -1]
    for elem in [*around, *found]:
        given = np.array([elem], dtype=np.int32)
        for z in (None, np.array([1e3]), np.array([deepest])):
            beds, cells = _ask(s.mesh, lon, lat, elem=given, z=z)
            assert beds[0] == want, (elem, z)
            assert cells[0] in around and s.bed[cells[0]] == deepest
        assert given[0] == elem                         # not written to


def test_on_an_edge_of_quads_and_triangles():
    """The edge at 2 E and the one between the triangles.  Mutant: the padding -1 read as the last
    node, which makes a triangle a quad."""
    for pad in ("-1", "first"):
        mesh = _mixed(pad)
        beds = [_ask(mesh, 2.0, 0.4, elem=np.array([e], np.int32))[0][0] for e in (1, 2)]
        assert beds == [np.nextafter(40.0, 0.0)] * 2
        last = np.array([3], np.int32)
        assert _ask(mesh, 2.5, 0.5, elem=last)[0][0] == np.nextafter(30.0, 0.0)
        assert _ask(mesh, 2.2, 0.9, elem=last)[0][0] == np.nextafter(5.0, 0.0)      # inside it


def test_the_tie_is_stable():
    """Asked again with its own result as the depth it gives that result.

    Mutant: the bed of the element found."""
    s = stair([20.0, 20.0, 40.0, 40.0], layout="node")
    lon, lat = np.array([0.2, 0.2, 0.2, 0.19, 0.27]), np.array([0.2, 0.17, 0.13, 0.17, 0.17])
    for first in (None, np.full(5, 1e3)):
        beds, cells = _ask(s.mesh, lon, lat, z=first)
        np.testing.assert_array_equal(beds, np.nextafter([40.0, 40, 40, 20, 40], 0.0))
        again, same = _ask(s.mesh, lon, lat, z=beds, elem=cells)
        np.testing.assert_array_equal(again, beds)
        np.testing.assert_array_equal(same, cells)
        np.testing.assert_array_equal(_ask(s.mesh, lon, lat, z=beds)[0], beds)


def test_on_the_shallower_bed_of_an_edge_the_deeper_counts():
    """At exactly the shallower bed either element handed in gives the deeper bed and its element.
    Above it the element found is taken: open water costs no second look.

    Mutants: asked only where ``z > bed``; asked at every depth; the element found returned."""
    s = stair([40.0, 40.0, 20.0, 20.0], layout="node")
    pair = _touching(s.mesh, 0.2, 0.17)
    deep, shallow = pair[np.argsort(-s.bed[pair])]
    assert (s.bed[deep], s.bed[shallow]) == (40.0, 20.0)
    on = np.nextafter(20.0, 0.0)
    for elem in (deep, shallow):
        beds, cells = _ask(s.mesh, 0.2, 0.17, z=np.array([on]), elem=np.array([elem], np.int32))
        assert (beds[0], cells[0]) == (np.nextafter(40.0, 0.0), deep)
    beds, cells = _ask(s.mesh, 0.2, 0.17, z=np.nextafter([on], 0.0), elem=np.array([shallow], np.int32))
    assert (beds[0], cells[0]) == (on, shallow)


def test_outside_the_mask_and_outside_the_mesh():
    """No cell and no bed there; a known element is taken, an unknown one (-1) searched.

    Mutants: the mask left out; ``elem`` ignored; -1 taken for "no element"."""
    from kelp.numerics.bed import bed_of, beds_at
    s = stair([40.0, 40.0, 20.0, 20.0], layout="node")
    lon, lat = np.array([0.05, 0.31, 0.31, 0.9]), np.full(4, 0.17)
    mask = np.array([True, True, False, True])
    near = find_nearest_nodes(s.mesh, lon, lat)
    beds, cells = beds_at(s.mesh, bed_of(s.mesh), lon, lat, near, mask)
    np.testing.assert_array_equal(beds, [*np.nextafter([40.0, 20.0], 0.0), np.inf, np.inf])
    assert (cells[:2] >= 0).all() and (cells[2:] == -1).all()
    given = np.array([cells[1], -1, cells[1], -1], dtype=np.int32)
    beds, back = beds_at(s.mesh, bed_of(s.mesh), lon, lat, near, mask, elem=given,
                         z=np.zeros(4))
    np.testing.assert_array_equal(beds, [*np.nextafter([20.0, 20.0], 0.0), np.inf, np.inf])
    np.testing.assert_array_equal(back, [cells[1], cells[1], -1, -1])


# ---------------------------------------------------------------------------
# the case for runs
# ---------------------------------------------------------------------------

def test_the_mesh_of_a_run(tmp_path):
    """Read by the reader of a run, the beds are those asked for."""
    from kelp.numerics.bed import bed_of
    from kelp.readers import get_reader
    t = run_case(tmp_path, [100.0, 60.0, 20.0, 60.0], [[0.23, 60.23, 7.0]], n_steps=2)
    assert t.lon.size > 1 and np.isfinite(t.lon).all() and (np.diff(t.lon.ravel()) > 0).all()
    mesh = get_reader("fesom2").load_mesh(SimpleNamespace(meshpath=str(t.mesh_file)))
    want = np.array([100.0, 60.0, 20.0, 60.0])[(mesh.elem_center_lon / 0.5).astype(int)]
    np.testing.assert_array_equal(bed_of(mesh).depth, np.nextafter(want, 0.0))


def test_a_bottom_cell_that_reaches_below_its_level():
    """The last wet layer ends at 20 m, the bottom cell of the model at 23 m: the velocities end at
    20 m, and there the particle is held.  Above its level, 18 m, the bed of the model counts.
    Mutant: the bed of the model alone -> 23 m, in a layer of rock."""
    from kelp.numerics.bed import bed_of
    mesh = stair([20.0, 20.0, 40.0], layout="element").mesh
    mesh.metadata["elem_bed"] = np.array(mesh.metadata["elem_bed"], dtype=np.float64)
    mesh.metadata["elem_bed"][:2] = 23.0, 18.0
    np.testing.assert_array_equal(bed_of(mesh).depth[:2], np.nextafter([20.0, 18.0], 0.0))
