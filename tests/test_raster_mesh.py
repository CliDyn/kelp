"""What the readers with speeds on the cell sides share: the mesh from single cells or a raster
of corners (``readers/_raster.py``) and the stretch of the sides (``readers/_sides.py``)."""
import hashlib
from dataclasses import replace

import numpy as np
import pytest

from kelp.core.config import MeshConfig, ModeConfig
from kelp.core.side_grid import E, N, S, W, SideGrid, ZLevelSides
from kelp.readers._raster import QuadGrid, RasterGrid, build_quad_mesh, build_raster_mesh
from kelp.readers._sides import side_stretch
from kelp.readers.mitgcm.reader import MitgcmReader
from tests._mitgcm_files import box, make, save, uniform

# ---------------------------------------------------------------------------
# a reader that was there before
# ---------------------------------------------------------------------------

#: check sums of the arrays of a box with an open edge that its file does not mark, and of a
#: globe, taken before the reader shared its parts with others
SUMS = {
    "nodes_lon": ("9b8d026557f885f6", "069b2be57dd809af"),
    "nodes_lat": ("4133a4481e2f3422", "b98e63459a1c94d8"),
    "depth": ("60e3bf12fd449c35", "4c876ad29b93eea7"),
    "elem_nodes": ("eb3027570543c01c", "b038f0b1ea0172b2"),
    "elem_center_lon": ("6b7470a7e0c2f173", "787efbe96352cfac"),
    "elem_center_lat": ("5c7da70f63e1d4f5", "ccca4ec1b5770313"),
    "sigma": ("75aaedd111cfef12", "75aaedd111cfef12"),
    "cell_sides": ("8e91ae9a3e4baaeb", "06f6f2dd69208db3"),
    "cell_side_sign": ("b3991bf336599c18", "e397262434b4cc95"),
    "side_width": ("a5bb252beae14b42", "f9185adf0dc80afd"),
    "cell_area": ("71451b18d212a216", "fbcb1e921d004b9d"),
    "cell_levels": ("ee988e7ff7399365", "23a9788aa37f5fe0"),
    "n_wet": ("e79df89bfd63a4b1", "cfec5dcc0ae6eecc"),
    "closed_sides": ("e19c9dca392c7466", "a2ad19261d7e9c23"),
    "zw": ("75aaedd111cfef12", "75aaedd111cfef12"),
    "cell_bottom_e3": ("6ebdac51f21f9435", "02423da26f4da53a"),
    "side_kb": ("0e7a96950306b56a", "7aa3730366cf0fd0"),
    "side_e3": ("1767dbed936779d0", "e5706072c75ddd42"),
    "u": ("2167439e499b0ca5", "4a870ca8fcf81b8e"),
    "w": ("bb4e1ffaea013305", "61ed960752b02007"),
    "scalar": ("677df9873df06fa1", "97b77046859219e0"),
}


def _files(folder, which):
    """Files whose numbers do not depend on the machine: what went through a sine is rounded."""
    if which == "box":
        b, form = box(3.0, 0.25, 9, 54.0, 56.0, 8, seed=4, lowest=1, islands=((3, 4), (3, 5), (6, 0))), "gluemncbig"
    else:
        b, form = box(-180.0, 30.0, 12, -60.0, 60.0, 7, seed=5, lowest=2, islands=((2, 3), (5, 11))), "xmitgcm"
    grid, data = make(form, uniform(0.3, -0.2), b, amp=(1.0, -0.7), land=np.nan,
                      inside=None if which == "box" else True)
    save(folder, *(ds.map(lambda a: a.round(6) if a.dtype.kind == "f" else a, keep_attrs=True)
                   for ds in (grid, data)))
    return "Temp" if which == "box" else "THETA"


def _sum(a) -> str:
    a = np.ascontiguousarray(a)
    return hashlib.sha256(f"{a.dtype.str}{a.shape}".encode() + a.tobytes()).hexdigest()[:16]


def _sums(folder, which) -> dict:
    scalar = _files(folder, which)
    mode = ModeConfig(Fdrift3D=True, Fdrift2D=False, sample_vars=[scalar])
    mesh = MitgcmReader.load_mesh(MeshConfig(type="mitgcm", meshpath=str(folder / "grid.nc")))
    ds = MitgcmReader.open_dataset(str(folder / "data.nc"), mode_cfg=mode)
    MitgcmReader.prepare(mesh, ds, mode_cfg=mode)
    vel = MitgcmReader.read_velocities(ds, 1, mesh, mode, sample_vars=[scalar])
    ds.close()
    s, v = mesh.sides, mesh.sides.vertical
    arrays = {**{n: getattr(mesh, n) for n in ("nodes_lon", "nodes_lat", "depth", "elem_nodes",
                                               "elem_center_lon", "elem_center_lat", "sigma")},
              **{n: getattr(s, n) for n in ("cell_sides", "cell_side_sign", "side_width", "cell_area",
                                            "cell_levels", "n_wet", "closed_sides")},
              **{n: getattr(v, n) for n in ("zw", "cell_bottom_e3", "side_kb", "side_e3")},
              "u": vel.u, "w": vel.w, "scalar": vel.scalars[scalar]}
    return {n: _sum(a) for n, a in arrays.items()}


@pytest.mark.parametrize("which", ["box", "globe"])
def test_mitgcm_keeps_its_bits(tmp_path, which):
    assert _sums(tmp_path, which) == {n: s[which == "globe"] for n, s in SUMS.items()}


# ---------------------------------------------------------------------------
# the raster
# ---------------------------------------------------------------------------

def _raster(land):
    """Two rows of three cells of one degree on 5 x 4 corners, two layers; cell (0, 0) is the
    mesh, (0, 1) east of it is water that the reader leaves out, the others are land."""
    lon, lat = np.meshgrid(np.arange(4.0), np.arange(3.0))
    has_cell = np.zeros((3, 4), bool)
    has_cell[:2, :3] = True
    wet = np.zeros((3, 4), bool)
    wet[0, 0] = True
    width = np.arange(12.0).reshape(3, 4) + 100.0
    return RasterGrid(lon=lon, lat=lat, wrap=False, has_cell=has_cell, wet=wet, land=land,
                      width_u=width, width_v=width + 100.0, area=np.full((3, 4), 1e4),
                      zw=np.array([0.0, 10.0, 30.0]))


def _columns(cells, u_ids, v_ids):
    """One and a half layers in the cell; its east side is open, the other three are land."""
    n = np.where(cells == 0, 2, 0).astype(np.int32)
    return ((n, np.where(n > 0, 5.0, 0.0)),
            (np.where(u_ids == 1, 2, 0).astype(np.int32), np.where(u_ids == 1, 5.0, 0.0)),
            (np.zeros(v_ids.size, np.int32), np.zeros(v_ids.size)))


def test_water_beyond_an_edge_is_no_wall():
    land = np.ones((3, 4), bool)
    land[0, 0] = land[0, 1] = False
    mesh, ids = build_raster_mesh(_raster(land), "test", "test grid", _columns, 6.4e6)
    np.testing.assert_array_equal(ids.cells, [0, 4, 5])         # not cell 1, the water
    np.testing.assert_array_equal(ids.used, [0, 1, 12, 16])     # U west and east, V south and north
    assert ids.n_u == 2 and mesh.r_earth == 6.4e6
    s = mesh.sides
    assert s.n_wet == 1 and s.vertical.cell_metres == "shrunk"
    np.testing.assert_array_equal(s.cell_sides[0, [W, E, S, N]], [0, 1, 2, 3])
    np.testing.assert_array_equal(s.closed_sides, [True, False, True, True])
    np.testing.assert_array_equal(s.side_width, [100.0, 101.0, 200.0, 204.0])
    np.testing.assert_array_equal(mesh.sigma, [0.0, 10.0, 30.0])
    np.testing.assert_array_equal(mesh.depth[mesh.elem_nodes[0]], 15.0)
    # beyond the open side there is no cell: a particle leaves the mesh there
    east = np.isin(mesh.elem_nodes, mesh.elem_nodes[0, [1, 2]]).sum(axis=1) == 2
    np.testing.assert_array_equal(np.flatnonzero(east), [0])


def test_a_raster_without_levels_or_water():
    grid = replace(_raster(np.ones((3, 4), bool)), zw=None)
    mesh, _ = build_raster_mesh(grid, "test", "test grid", _columns)
    assert mesh.sides.vertical is None and mesh.sigma.size == 0
    with pytest.raises(ValueError, match="^test grid: no wet cell with its four sides"):
        build_raster_mesh(replace(grid, wet=grid.land & False), "test", "test grid", _columns)


# ---------------------------------------------------------------------------
# cells that lie on no raster
# ---------------------------------------------------------------------------

def _quad_mesh(lon, lat, quads, points, **changes):
    """Cells of one layer of 10 m, all wet with open sides unless ``changes`` say otherwise; the
    side place ``p`` is ``100 + p`` metres wide."""
    n = len(quads)
    grid = QuadGrid(lon=np.array(lon, float), lat=np.array(lat, float), quads=np.array(quads),
                    points=np.array(points), wet=np.ones(n, bool), land=np.zeros(n, bool),
                    width=100.0 + np.arange(np.max(points) + 1), area=1e4 + np.arange(n),
                    zw=np.array([0.0, 10.0]), place=lambda cell: f"cell {cell} of the list")
    grid = replace(grid, **changes)

    def columns(cells, places):
        of_cells = grid.wet[cells].astype(np.int32)
        return (of_cells, 10.0 * of_cells), (np.ones(places.size, np.int32), np.full(places.size, 10.0))

    return build_quad_mesh(grid, "test", "test grid", columns)


def test_a_corner_of_three_cells():
    """Three wet cells fill the full turn around node 0, the north side of the first is the west
    side of the third.  One dry cell is far away, one touches the wet ones with a corner."""
    turn = np.deg2rad(60.0 * np.arange(6))
    mesh, ids = _quad_mesh(
        np.r_[0.0, np.cos(turn), 2.0, 1.5, 1.5, 0.5, 5.0, 6.0, 6.0, 5.0],
        np.r_[0.0, np.sin(turn), 0.0, 0.85, 1.7, 1.7, 5.0, 5.0, 6.0, 6.0],
        quads=[[11, 12, 13, 14], [2, 3, 0, 1], [3, 4, 5, 0], [0, 5, 6, 1], [2, 8, 9, 10]],
        points=[[20, 21, 22, 23], [6, 4, 7, 2], [4, 3, 5, 0], [2, 8, 0, 9], [24, 25, 26, 27]],
        wet=np.array([0, 1, 1, 1, 0], bool), land=np.array([1, 0, 0, 0, 1], bool))
    np.testing.assert_array_equal(ids.cells, [1, 2, 3, 4])
    np.testing.assert_array_equal(ids.used, [0, 2, 3, 4, 5, 6, 7, 8, 9])
    np.testing.assert_array_equal(ids.side_levels, 1)
    s = mesh.sides
    assert s.n_wet == 3 and mesh.nodes_lon.size == 10
    assert mesh.node_to_elems_count[0] == 3 and set(mesh.node_to_elems[0, :3]) == {0, 1, 2}
    np.testing.assert_array_equal(s.cell_sides[[0, 0, 1], [E, N, N]], s.cell_sides[[1, 2, 2], [W, W, S]])
    np.testing.assert_array_equal((s.side_cells >= 0).all(axis=1), np.isin(ids.used, [0, 2, 4]))
    np.testing.assert_array_equal(s.side_width, 100.0 + ids.used)
    np.testing.assert_array_equal(s.cell_area, 1e4 + ids.cells)


#: two cells side by side, joined at the nodes 1 and 2; the second one is turned
TWO = dict(lon=[0, 1, 1, 0, 2, 2], lat=[0, 0, 1, 1, 0, 1])


def test_east_of_one_cell_is_south_of_the_other():
    mesh, ids = _quad_mesh(**TWO, quads=[[0, 1, 2, 3], [2, 1, 4, 5]], points=[[0, 1, 2, 3], [4, 5, 1, 6]])
    s = mesh.sides
    assert s.cell_sides[0, E] == s.cell_sides[1, S] == 1 and ids.used.size == 7
    np.testing.assert_array_equal(s.side_cells[1], [0, 1])
    # what leaves the first cell through the joint enters the second one
    np.testing.assert_array_equal(s.cell_side_sign[[0, 1], [E, S]], 1)


def test_east_of_one_cell_cannot_be_north_of_the_other():
    """One speed that is positive out of both cells: such a joint needs a sign."""
    with pytest.raises(ValueError, match="cell 0 side E and cell 1 side N .* same outward sign"):
        _quad_mesh(**TWO, quads=[[0, 1, 2, 3], [4, 5, 2, 1]], points=[[0, 1, 2, 3], [4, 5, 6, 1]])


def test_a_cell_without_a_place():
    """Three wet cells in a row, no place for the east side of the last one: it is no cell of the
    mesh and no coast.  The dry cell north of the first one has no place for any side and is coast,
    the one south of it has no corner in the south-west and is none."""
    n = -1
    mesh, ids = _quad_mesh(
        [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, -1],
        quads=[[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [4, 5, 9, 8], [n, 10, 1, 0]],
        points=[[0, 1, 2, 3], [1, 4, 5, 6], [4, n, 7, 8], [n, n, n, n], [9, 10, 11, 2]],
        wet=np.array([1, 1, 1, 0, 0], bool), land=np.array([0, 0, 1, 1, 1], bool))
    np.testing.assert_array_equal(ids.cells, [0, 1, 3])
    np.testing.assert_array_equal(ids.used, np.arange(7))
    s = mesh.sides
    assert s.n_wet == 2 and not s.closed_sides[s.cell_sides[1, E]]
    np.testing.assert_array_equal(s.side_cells[s.cell_sides[1, E]], [1, -1])


def test_a_cell_at_a_pole_is_named_by_its_place():
    with pytest.raises(ValueError, match=r"^test grid: 1 wet cells lie at a pole of the run's frame, "
                                         "the first one is cell 1 of the list; set mesh.rotation: fesom2"):
        _quad_mesh([0, 1, 1, 0, 60, 61, 61, 60], [0, 0, 1, 1, 89, 89, 90, 90],
                   quads=[[0, 1, 2, 3], [4, 5, 6, 7]], points=[[0, 1, 2, 3], [4, 5, 6, 7]])


# ---------------------------------------------------------------------------
# the stretch of the sides
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rule", ["column", "layer"])
def test_side_stretch_weights(rule):
    """Two cells of one layer, 20 m and 10 m deep, with areas 1 and 3; the side has 10 m, the sea
    surface stands 2 m and 1 m above its place at rest."""
    depth = np.array([20.0, 10.0])
    cell_of = np.array([0, 1, 0, 0, 1, 1, 1])                       # side 1 lies between the two
    zl = ZLevelSides(np.array([0.0, 20.0]), depth, np.zeros(7, np.int32), depth[cell_of], "shrunk")
    sides = SideGrid(np.array([[0, 1, 2, 3], [1, 4, 5, 6]], np.int32), np.ones((2, 4), np.int8),
                     np.ones(7), np.array([1.0, 3.0]), np.array([1, 1], np.int32), 2,
                     np.zeros(7, bool), zl)
    J = 1.0 + np.array([2.0, 1.0]) / depth
    for weights, eta in ((None, (1 * 2.0 + 3 * 1.0) / 4), (np.ones(2), (2.0 + 1.0) / 2)):
        want = J[cell_of]                                           # the sides of one cell alone
        want[1] = 1.0 + eta / 10.0
        np.testing.assert_allclose(side_stretch(J, sides, rule, weights=weights)[0], want, rtol=1e-15)
    np.testing.assert_array_equal(side_stretch(J, sides, rule),
                                  side_stretch(J, sides, rule, weights=sides.cell_area))
