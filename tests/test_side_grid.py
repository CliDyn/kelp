"""Velocity on cell sides: ``SideGrid``, its checks and the reader helpers.

Synthetic quadrilateral grids only.  The hand-numbered block has four cells and
twelve sides; the raster cases take the seam, both kinds of north fold and an
open crop from the C-grid layout code of the readers.
"""
import dataclasses

import numpy as np
import pytest

from kelp.core.mesh import Mesh
from kelp.core.side_grid import E, N, S, W, SideGrid, ZLevelSides, check_side_grid
from kelp.readers._sides import compact_sides, gather, w_from_side_fluxes
from kelp.readers.nemo._layout import (NemoCgridLayout, detect_nemo_cgrid_layout,
                                       nemo_cgrid_canonical, nemo_cgrid_to_canonical)
from kelp.readers.nemo._mesh import build_nemo_cgrid_mesh
from kelp.readers.nemo._vertical import (_partial_level, nemo_cgrid_thickness,
                                         nemo_cgrid_w_from_continuity)
from tests._nemo_cgrid_orca import NC, NY
from tests.test_nemo_cgrid import ORCA_IDS, ORCA_LAYOUTS, _orca_fields

# ---------------------------------------------------------------------------
# The hand-numbered 2 x 2 block, one dry cell east of it
#
#   6 --25-- 7 --26-- 8            nodes at the crossings, side points between
#   |        |        |            them; cell 0 is south-west, 1 south-east,
#  20   2   21   3   22            2 north-west, 3 north-east
#   |        |        |
#   3 --15-- 4 --16-- 5 ------ 10
#   |        |        |         |
#  10   0   11   1   12   (4)   |
#   |        |        |         |
#   0 --5--- 1 --6--- 2 ------- 9
# ---------------------------------------------------------------------------
NODES = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7], [2, 9, 10, 5]])
POINTS = np.array([[10, 11, 5, 15], [11, 12, 6, 16], [20, 21, 15, 25], [21, 22, 16, 26]])
USED = [5, 6, 10, 11, 12, 15, 16, 20, 21, 22, 25, 26]
CS = np.array([[2, 3, 0, 5], [3, 4, 1, 6], [7, 8, 5, 10], [8, 9, 6, 11], [-1, -1, -1, -1]], np.int32)
WET = 4
SG = np.r_[np.ones((WET, 4), np.int8), np.zeros((1, 4), np.int8)]
# two levels; cells 1 and 3 have a thin bottom cell, cell 2 has one level
VERT = ZLevelSides(zw=np.array([0.0, 8.0, 16.0]), cell_bottom_e3=np.array([8.0, 4.0, 8.0, 2.0, 0.0]),
                   side_kb=np.array([-1, 1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1], np.int32),
                   side_e3=np.array([0, 4, 0, 4, 4, 0, 2, 0, 0, 2, 0, 2.0]), cell_metres="shrunk")


def _block(**change) -> SideGrid:
    """The block as a 2-D ``SideGrid``; ``change`` replaces fields."""
    grid = SideGrid(cell_sides=CS, cell_side_sign=SG, side_width=np.full(12, 2.0),
                    cell_area=np.r_[np.full(WET, 4.0), 0.0],
                    cell_levels=np.array([1, 1, 1, 1, 0], np.int32), n_wet=WET)
    return dataclasses.replace(grid, **change)


def _block_3d(**change) -> SideGrid:
    """The block with two levels; ``change`` replaces fields of the vertical part."""
    return _block(cell_levels=np.array([2, 2, 1, 2, 0], np.int32),
                  vertical=dataclasses.replace(VERT, **change))


def _put(a, where, value):
    out = np.array(a)
    out[where] = value
    return out


def test_side_order():
    assert (W, E, S, N) == (0, 1, 2, 3)


def test_compact_sides_numbers_a_block():
    signs = np.array([[1, -1, 1, 1], [1, 1, 1, 1], [1, 1, -1, 1], [1, 1, 1, 1.0]])
    cs, sg, used = compact_sides(POINTS, signs, 1)
    np.testing.assert_array_equal(used, USED)
    np.testing.assert_array_equal(cs, CS)
    np.testing.assert_array_equal(sg[:WET], signs)
    np.testing.assert_array_equal(sg[WET:], 0)
    assert cs.dtype == np.int32 and sg.dtype == np.int8
    np.testing.assert_array_equal(used[cs[:WET]], POINTS)


def test_compact_sides_without_a_ring_and_wrong_shapes():
    cs, sg, _ = compact_sides(POINTS, np.ones((WET, 4)), 0)
    assert cs.shape == sg.shape == (WET, 4)
    with pytest.raises(ValueError, match=r"\(n_wet, 4\)"):
        compact_sides(POINTS[:, :3], np.ones((WET, 3)), 0)
    with pytest.raises(ValueError, match=r"\(n_wet, 4\)"):
        compact_sides(POINTS, np.ones((WET, 1)), 0)


def test_check_accepts_the_block():
    check_side_grid(_block(), NODES)
    check_side_grid(_block_3d(), NODES)
    assert _block().n_sides == 12
    bare = _block(side_width=np.empty(0), cell_area=np.empty(0))    # neither is needed in 2-D
    check_side_grid(bare, NODES)
    assert bare.n_sides == 12


REFUSED = {
    # what a reader can get wrong: (fields of the grid, text)
    "swapped_w_e": (dict(cell_sides=_put(CS, 0, [3, 2, 0, 5])),
                    r"cell 0 side W and cell 1 side W share side 3 .* corner nodes"),
    "swapped_w_e_later": (dict(cell_sides=_put(CS, 3, [9, 8, 6, 11])),
                          r"cell 2 side E and cell 3 side E share side 8 .* corner nodes"),
    "swapped_w_s": (dict(cell_sides=_put(CS, 3, [6, 9, 8, 11])),        # one corner node in common
                    r"cell 1 side N and cell 3 side W share side 6 .* corner nodes"),
    "flipped_sign": (dict(cell_side_sign=_put(SG, (0, E), -1)),
                     r"cell 0 side E and cell 1 side W share side 3 .* outward sign"),
    "flipped_sign_later": (dict(cell_side_sign=_put(SG, (3, S), -1)),
                           r"cell 1 side N and cell 3 side S share side 6 .* outward sign"),
    "three_cells": (dict(cell_sides=_put(CS, (3, N), 3)),
                    r"side 3 belongs to 3 wet cells: cell 0 side E, cell 1 side W, cell 3 side N"),
    "no_side": (dict(cell_sides=_put(CS, (2, S), -1)), r"cell 2 side S names side -1"),
    "beyond_the_last": (dict(cell_sides=_put(CS, (1, E), 12)), r"cell 1 side E names side 12"),
    "ring_with_a_side": (dict(cell_sides=_put(CS, (4, W), 4)), r"dry cell 4 side W names side 4"),
    "ring_with_a_sign": (dict(cell_side_sign=_put(SG, (4, S), 1)), r"dry cell 4 side S has sign 1"),
    "ring_with_negative_levels": (dict(cell_levels=np.array([1, 1, 1, 1, -1], np.int32)),
                                  r"cell 4 has -1 levels"),
    "unused_side": (dict(side_width=np.full(13, 2.0)), r"side 12 belongs to no wet cell"),
    "unused_side_without_widths": (dict(side_width=np.empty(0), cell_sides=np.where(CS == 11, 12, CS)),
                                   r"side 11 belongs to no wet cell"),
    "sign_zero": (dict(cell_side_sign=_put(SG, (1, N), 0)), r"cell 1 side N has sign 0"),
    "zero_width": (dict(side_width=_put(np.full(12, 2.0), 6, 0.0)), r"cell 1 side N .*width 0"),
    "negative_width": (dict(side_width=_put(np.full(12, 2.0), 9, -2.0)), r"cell 3 side E .*width -2"),
    "nan_width": (dict(side_width=_put(np.full(12, 2.0), 9, np.nan)), r"cell 3 side E .*width nan"),
    "zero_area": (dict(cell_area=np.array([4.0, 4, 0, 4, 0])), r"cell 2 .*area 0"),
    "ring_first": (dict(cell_levels=np.array([1, 0, 1, 1, 1], np.int32)), r"cell 1 .*wet cells come first"),
    "ring_is_wet": (dict(cell_levels=np.ones(5, np.int32)), r"cell 4 .*wet cells come first"),
    "no_wet_cell": (dict(n_wet=0), r"n_wet"),
    "width_shape": (dict(side_width=np.ones((12, 1))), r"side_width"),
    "area_shape": (dict(cell_area=np.ones(4)), r"cell_area"),
    "levels_shape": (dict(cell_levels=np.ones(4, np.int32)), r"cell_levels"),
    "sides_type": (dict(cell_sides=CS.astype(np.int64)), r"cell_sides.*int32"),
}


@pytest.mark.parametrize("case", REFUSED)
def test_check_refuses(case):
    change, text = REFUSED[case]
    with pytest.raises(ValueError, match=text):
        check_side_grid(_block(**change), NODES)


REFUSED_3D = {
    "interfaces_not_increasing": (dict(zw=np.array([0.0, 8.0, 8.0])), r"zw"),
    "too_few_interfaces": (dict(zw=np.array([0.0, 8.0])), r"cell 0 has 2 levels.* 1"),
    "bottom_thickness": (dict(cell_bottom_e3=_put(VERT.cell_bottom_e3, 3, 0.0)), r"cell 3 .*thickness 0"),
    "partial_level": (dict(side_kb=_put(VERT.side_kb, 4, 2)), r"side 4 .*level 2"),
    "negative_side_thickness": (dict(side_e3=_put(VERT.side_e3, 4, -1.0)), r"side 4 .*thickness -1"),
    "zero_thickness_between_wet_cells": (dict(side_e3=_put(VERT.side_e3, 6, 0.0)),
                                         r"cell 1 side N .*side 6 .*thickness 0"),
    "side_kb_shape": (dict(side_kb=np.full(3, -1, np.int32)), r"side_kb"),
    "metres": (dict(cell_metres="full"), r"cell_metres"),
}


@pytest.mark.parametrize("case", REFUSED_3D)
def test_check_refuses_the_vertical_part(case):
    change, text = REFUSED_3D[case]
    with pytest.raises(ValueError, match=text):
        check_side_grid(_block_3d(**change), NODES)


def test_check_needs_the_area_in_3d_and_quads():
    with pytest.raises(ValueError, match="cell_area"):
        check_side_grid(dataclasses.replace(_block_3d(), cell_area=np.empty(0)), NODES)
    with pytest.raises(ValueError, match="elem_nodes"):
        check_side_grid(_block(), NODES[:, :3])


def test_a_dry_side_may_have_no_thickness():
    """Side 4 has one wet cell only: whether it is land is the reader's knowledge."""
    check_side_grid(_block_3d(side_e3=_put(VERT.side_e3, 4, 0.0)), NODES)


def test_two_sides_on_one_edge_must_both_be_dry():
    """Two different land faces may lie on one edge; two halves of an open side
    are one side with two names."""
    cs, sg, used = compact_sides(_put(POINTS, (1, W), 13), np.ones((WET, 4)), 1)
    grid = _block(cell_sides=cs, cell_side_sign=sg, side_width=np.full(len(used), 2.0))
    a, b = cs[0, E], cs[1, W]
    assert grid.n_sides == 13 and a != b
    dry = np.zeros(13, bool)
    text = (rf"cell 0 side E \(side {a}\) and cell 1 side W \(side {b}\) "
            "lie on the same edge but are two sides")
    for mask in (None, dry, _put(dry, a, True), _put(dry, b, True)):
        with pytest.raises(ValueError, match=text):
            check_side_grid(grid, NODES, mask)
    check_side_grid(grid, NODES, _put(dry, [a, b], True))


def test_dry_sides_is_a_mask_of_the_sides():
    for bad in (np.zeros(11, bool), np.zeros(12, np.int8)):
        with pytest.raises(ValueError, match="dry_sides"):
            check_side_grid(_block(), NODES, bad)
    check_side_grid(_block(), NODES, np.ones(12, bool))


def _turned_block():
    """The 3-D block, the axes of cell 1 turned by a quarter: its +xi points
    north, its +eta west, so its side N is the side E of cell 0."""
    grid = _block_3d()
    return (dataclasses.replace(grid, cell_sides=_put(CS, 1, [1, 6, 4, 3]),
                                cell_side_sign=_put(SG, 1, [1, 1, -1, -1])),
            _put(NODES, 1, [2, 5, 4, 1]))


def test_a_side_along_x_of_one_cell_and_along_y_of_the_next():
    grid, nodes = _turned_block()
    check_side_grid(grid, nodes)
    u = np.arange(24.0).reshape(2, 12)
    np.testing.assert_array_equal(w_from_side_fluxes(u, grid), w_from_side_fluxes(u, _block_3d()))
    bad = dataclasses.replace(grid, cell_side_sign=_put(grid.cell_side_sign, (1, N), 1))
    with pytest.raises(ValueError, match=r"cell 0 side E and cell 1 side N share side 3 .* outward sign"):
        check_side_grid(bad, nodes)


@pytest.mark.parametrize("shape,dtype", [((8,), np.float32), ((3, 8), np.float32), ((2, 3, 8), np.float64)])
def test_gather(shape, dtype):
    a = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
    ids = np.array([6, 0, 3])
    for src in (a, np.asfortranarray(a)):
        out = gather(src, ids)
        np.testing.assert_array_equal(out, a[..., ids])
        assert out.dtype == dtype and out.flags.c_contiguous and not np.shares_memory(out, src)


def test_mesh_fields():
    """The two slots are empty by default and follow a copy of the mesh."""
    f = {x.name: x for x in dataclasses.fields(Mesh)}
    for name in ("sides", "reader_data"):
        assert f[name].default is None and not f[name].repr and not f[name].compare
    z = np.zeros(1)
    mesh = Mesh("m", z, z, z, NODES, z, z, NODES, z)
    assert mesh.sides is None and mesh.reader_data is None
    mesh.sides = _block()
    assert dataclasses.replace(mesh, depth=z + 1).sides is mesh.sides


# ---------------------------------------------------------------------------
# w from the fluxes through the sides
# ---------------------------------------------------------------------------
def test_w_of_the_block():
    """Two levels, dyadic numbers; the axis of side 6 is turned round, so both
    of its cells carry the sign -1 there."""
    grid = _block_3d()
    sg = _put(grid.cell_side_sign, ([1, 3], [N, S]), -1)
    grid = dataclasses.replace(grid, cell_side_sign=sg)
    check_side_grid(grid, NODES)
    u = np.array([[0, 0, 0, 1, 0, 2, 3, 0, -1, 0, 0, 0],
                  [0, 0, 0, 2, 0, 0, -4, 0, 0, 0, 0, 0.0]])
    w = w_from_side_fluxes(u, grid)
    # cell 0: level 1: 2*2*4 = 16 out; level 0: (1 + 2)*2*8 = 48 out; area 4
    # cell 1: level 1: -(-4)*2*2 - 16 = 0; level 0: -3*16 - 16 = -64
    # cell 2 (one level): (-1 - 2)*16 = -48
    # cell 3: level 1: -(4*4) = -16; level 0: 3*16 + 16 = 64
    np.testing.assert_array_equal(w, [[16, -16, -12, 12, 0], [4, 0, 0, -4, 0], [0, 0, 0, 0, 0]])
    assert w.dtype == np.float64 and w.flags.c_contiguous


def test_w_refuses_what_it_cannot_integrate():
    u = np.zeros((2, 12))
    grid = _block_3d()
    for bad, text in ((_block(), "3-D"),
                      (dataclasses.replace(grid, side_width=np.empty(0)), "side_width"),
                      (dataclasses.replace(grid, cell_area=np.empty(0)), "cell_area")):
        with pytest.raises(ValueError, match=text):
            w_from_side_fluxes(u, bad)
    with pytest.raises(ValueError, match=r"\(2, 12\)"):
        w_from_side_fluxes(u[:, :11], grid)


def _cells_of_raster(tmask, lay):
    """Wet cells of a canonical raster: ``(j, i, point ids, signs, corner ids)``.

    A side point is the canonical face point: ``j*nx + i`` for the faces along
    x, ``ny*nx + j*nx + i`` for those along y; a corner is ``j*nx + i``."""
    ny, nx = lay.shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    cj, ci, _ = nemo_cgrid_canonical("T", jj, ii, lay)
    j, i = np.nonzero((tmask > 0.5) & (cj == jj) & (ci == ii) & (jj >= 1) & (ii >= 1))
    ids, signs, corners = [], [], []
    for kind, base, dj, di in (("U", 0, 0, -1), ("U", 0, 0, 0), ("V", ny * nx, -1, 0), ("V", ny * nx, 0, 0)):
        pj, pi, s = nemo_cgrid_canonical(kind, j + dj, i + di, lay)
        ids.append(base + pj * nx + pi)
        signs.append(s)
    for dj, di in ((-1, -1), (-1, 0), (0, 0), (0, -1)):
        pj, pi, _ = nemo_cgrid_canonical("F", j + dj, i + di, lay)
        corners.append(pj * nx + pi)
    return j, i, np.stack(ids, 1), np.stack(signs, 1), np.stack(corners, 1)


def _face_min(a):
    """Of a T raster (..., ny, nx): the smaller value of the two cells of each
    face along x and along y (at the raster edge the cell's own)."""
    fx, fy = np.array(a), np.array(a)
    fx[..., :, :-1] = np.minimum(a[..., :, :-1], a[..., :, 1:])
    fy[..., :-1, :] = np.minimum(a[..., :-1, :], a[..., 1:, :])
    return fx, fy


def _compare_w(lay, nlev, e3b, zw, e2u, e1v, area, seed, masked):
    """Raster form against side form on random speeds; returns the side grid."""
    ny, nx = lay.shape
    K = len(zw) - 1
    canon = lambda a, kind, vector=False: nemo_cgrid_to_canonical(a, lay, kind, vector=vector)
    e3t = nemo_cgrid_thickness(zw, np.where(nlev > 0, nlev - 1, -1), e3b)
    e3 = [canon(a, k) for a, k in zip(_face_min(e3t), "UV")]
    # masked: 0 on land, as in a record; else speeds below the floor too, which must not count
    rng = np.random.default_rng(seed)
    u, v = (canon(rng.normal(size=(K, ny, nx)), k, True) for k in "UV")
    lev = _face_min(nlev)
    if masked:
        u, v = (a * (np.arange(K)[:, None, None] < fl) for a, fl in zip((u, v), lev))
    kb, th = zip(*(_partial_level(zw, a, (ny, nx)) for a in e3))
    e3u, e3v = (nemo_cgrid_thickness(zw, a.reshape(ny, nx), b.reshape(ny, nx)) for a, b in zip(kb, th))
    raster = nemo_cgrid_w_from_continuity(u, v, e2u, e1v, e3u, e3v, area, nlev)

    j, i, ids, signs, corners = _cells_of_raster(nlev, lay)
    cs, sg, used = compact_sides(ids, signs, 3)
    both = lambda a, b: gather(np.concatenate([a.reshape(a.shape[:-2] + (-1,)),
                                               b.reshape(b.shape[:-2] + (-1,))], axis=-1), used)
    ring = np.zeros(3)
    flat = [np.concatenate(p)[used] for p in (kb, th)]
    grid = SideGrid(cell_sides=cs, cell_side_sign=sg, side_width=both(e2u, e1v),
                    cell_area=np.r_[area[j, i], ring], cell_levels=np.r_[nlev[j, i], ring].astype(np.int32),
                    n_wet=j.size,
                    vertical=ZLevelSides(zw=zw, cell_bottom_e3=np.r_[e3b[j, i], ring],
                                         side_kb=flat[0], side_e3=flat[1], cell_metres="shrunk"))
    check_side_grid(grid, np.r_[corners, np.zeros((3, 4), corners.dtype)], both(*lev) == 0)
    w = w_from_side_fluxes(both(u, v), grid)
    assert (flat[0] >= 0).any() and np.abs(w[0]).max() > 0
    np.testing.assert_array_equal(w[:, :j.size], raster[:, j, i])
    np.testing.assert_array_equal(w[:, j.size:], 0.0)
    assert (w[np.arange(K + 1)[:, None] >= grid.cell_levels] == 0).all()
    return grid


@pytest.mark.parametrize("masked", [False, True], ids=["all", "masked"])
@pytest.mark.parametrize("seed", range(4))
def test_w_matches_raster_form(seed, masked):
    rng = np.random.default_rng(100 + seed)
    ny, nx, K = 7, 9, 5
    zw = np.r_[0.0, np.cumsum(rng.uniform(5.0, 50.0, K))]
    nlev = rng.integers(0, K + 1, (ny, nx))
    e3b = np.where(nlev > 0, np.diff(zw)[np.maximum(nlev - 1, 0)] * rng.uniform(0.2, 1.0, (ny, nx)), 0.0)
    e2u, e1v, area = rng.uniform(0.5e3, 2e3, (3, ny, nx))
    _compare_w(NemoCgridLayout((ny, nx)), nlev, e3b, zw, e2u, e1v, area * 1e3, seed, masked)


@pytest.mark.parametrize("masked", [False, True], ids=["all", "masked"])
@pytest.mark.parametrize("fold", ["T", "F"])
def test_w_matches_raster_form_across_a_fold(fold, masked):
    g, _lon, _lat, tmask, e2u, e1v, _u, _v = _orca_fields(fold, True)
    lay = g.canon
    K = 4
    rng = np.random.default_rng(7)
    zw = np.r_[0.0, np.cumsum(rng.uniform(5.0, 50.0, K))]
    nlev = np.where(tmask > 0.5, rng.integers(1, K + 1, lay.shape), 0)
    nlev = nemo_cgrid_to_canonical(nlev, lay, "T").astype(np.int32)
    thin = nemo_cgrid_to_canonical(rng.uniform(0.2, 1.0, lay.shape), lay, "T")
    e3b = np.where(nlev > 0, np.diff(zw)[np.maximum(nlev - 1, 0)] * thin, 0.0)
    area = nemo_cgrid_to_canonical(e2u * e1v, lay, "T")
    grid = _compare_w(lay, nlev, e3b, zw, e2u, e1v, area, 11, masked)
    assert (grid.cell_side_sign[:grid.n_wet] == -1).sum() > 5


# ---------------------------------------------------------------------------
# Seam, folds and an open crop: ids and signs of the canonical face points
# ---------------------------------------------------------------------------
def _side_grid_2d(ids, signs):
    cs, sg, used = compact_sides(ids, signs, 0)
    return SideGrid(cell_sides=cs, cell_side_sign=sg, side_width=np.empty(0), cell_area=np.empty(0),
                    cell_levels=np.ones(len(ids), np.int32), n_wet=len(ids)), used


def _ids_per_edge(ids, corners):
    """``{two corner nodes: set of side points}`` over the sides of all cells."""
    out = {}
    for k, (a, b) in enumerate(((0, 3), (1, 2), (0, 1), (3, 2))):
        for p, q, point in zip(corners[:, a], corners[:, b], ids[:, k]):
            out.setdefault((min(p, q), max(p, q)), set()).add(int(point))
    return out


@pytest.mark.parametrize("fold,halo", ORCA_LAYOUTS, ids=ORCA_IDS)
def test_fold_sides(fold, halo):
    g, flon, flat, tmask, _e2u, _e1v, _u, _v = _orca_fields(fold, halo)
    lay, _notes = detect_nemo_cgrid_layout(*g.xy["T"], *g.xy["F"])
    assert lay == g.raw and (lay.fold, lay.halo_row) == (fold, halo)
    ny, nx = lay.shape
    j, i, ids, signs, corners = _cells_of_raster(tmask, lay)
    grid, used = _side_grid_2d(ids, signs)
    wet_face = np.concatenate([a.ravel() for a in _face_min(tmask)])
    check_side_grid(grid, corners, wet_face[used] == 0)
    if fold == "T":                                            # the two land faces beside a pivot
        with pytest.raises(ValueError, match="lie on the same edge but are two sides"):
            check_side_grid(grid, corners)
    else:
        check_side_grid(grid, corners)
    # the same cells, in the same order and with the same corners, as the mesh
    mesh = build_nemo_cgrid_mesh(flon, flat, tmask, layout=lay)
    np.testing.assert_array_equal(mesh.nodes_lon[mesh.elem_nodes[:j.size]], flon.ravel()[corners])
    np.testing.assert_array_equal(mesh.nodes_lat[mesh.elem_nodes[:j.size]], flat.ravel()[corners])
    # across the fold two cells name one side with opposite signs, both "north"
    users = [np.argwhere(grid.cell_sides == s) for s in range(grid.n_sides)]
    north = [u for u in users if len(u) == 2 and (u[:, 1] == N).all()]
    assert len(north) > 5
    for (a, _), (b, _) in north:
        assert grid.cell_side_sign[a, N] == -grid.cell_side_sign[b, N]
    assert all(len(u) in (1, 2) for u in users)
    # one id per edge, except beside the two land cells at the pivots of a T fold
    double = [p for p in _ids_per_edge(ids, corners).values() if len(p) > 1]
    assert len(double) == (2 if fold == "T" else 0)
    for points in double:
        assert len(points) == 2 and (wet_face[sorted(points)] == 0).all()
        assert set(points) <= set(used.tolist())


def test_seam_sides():
    """Rows south of the fold: periodic, halo columns, the north edge open."""
    g, _lon, _lat, *_ = _orca_fields("T", True)
    rows = NY - 4
    lay, _notes = detect_nemo_cgrid_layout(*(a[:rows] for a in g.xy["T"] + g.xy["F"]))
    assert lay == NemoCgridLayout((rows, NC + 2), True, False, True, None)
    j, i, ids, signs, corners = _cells_of_raster(np.ones(lay.shape), lay)
    grid, _used = _side_grid_2d(ids, signs)
    check_side_grid(grid, corners)
    assert j.size == (rows - 1) * NC and (signs == 1).all()
    np.testing.assert_array_equal(ids[i == 1, W], ids[i == NC, E])
    n_users = np.bincount(grid.cell_sides.ravel())
    assert (n_users == 1).sum() == 2 * NC                      # south and north edge only


def test_open_crop_sides():
    ny, nx = 6, 12
    j, i, ids, signs, corners = _cells_of_raster(np.ones((ny, nx)), NemoCgridLayout((ny, nx)))
    grid, _used = _side_grid_2d(ids, signs)
    check_side_grid(grid, corners)
    n_users = np.bincount(grid.cell_sides.ravel())
    assert (n_users == 1).sum() == 2 * (ny - 1 + nx - 1)       # each edge side has one cell
    assert grid.n_sides == (ny - 1) * nx + ny * (nx - 1)


def test_an_open_side_with_two_names_is_refused():
    """One of the two cells names a point of its own for the side they share:
    every side then has one user, and only the common edge gives it away."""
    lay = NemoCgridLayout((6, 12))
    j, i, ids, signs, corners = _cells_of_raster(np.ones(lay.shape), lay)
    e = int(np.flatnonzero((j == 3) & (i == 5))[0])
    unused = 10_000
    assert unused not in ids
    grid, used = _side_grid_2d(_put(ids, (e, W), unused), signs)
    dry = np.zeros(used.size, bool)
    for mask in (None, dry):
        with pytest.raises(ValueError, match=rf"cell {e - 1} side E .* and cell {e} side W .* two sides"):
            check_side_grid(grid, corners, mask)
