"""Velocity on cell sides: ``SideGrid``, its checks and the reader helpers.

Synthetic quadrilateral grids only.  The hand-numbered block has four cells and
twelve sides; the raster cases take the seam, both kinds of north fold and an
open crop from the C-grid layout code of the readers.
"""
import dataclasses

import numpy as np
import pytest

from kelp.core.config import MeshConfig
from kelp.core.mesh import Mesh
from kelp.core.side_grid import E, N, S, W, SideGrid, ZLevelSides, check_side_grid, coast_cells
from kelp.numerics.diffusion import az_column_value_gradient
from kelp.numerics.side_velocity import cell_floor
from kelp.readers._sides import az_at_interfaces, compact_sides, gather, w_from_side_fluxes
from kelp.readers.nemo._layout import (NemoCgridLayout, detect_nemo_cgrid_layout,
                                       nemo_cgrid_canonical, nemo_cgrid_to_canonical)
from kelp.readers.nemo._mesh import build_nemo_cgrid_mesh
from tests import _side_reader
from tests import test_side_reader_contract as contract
from tests._nemo_cgrid_orca import NC, NY, canon_layout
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
                    cell_levels=np.array([1, 1, 1, 1, 0], np.int32), n_wet=WET,
                    closed_sides=np.zeros(12, bool))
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
    "unused_side": (dict(side_width=np.full(13, 2.0), closed_sides=np.zeros(13, bool)),
                    r"side 12 belongs to no wet cell"),
    "unused_side_without_widths": (dict(side_width=np.empty(0), closed_sides=np.zeros(13, bool),
                                        cell_sides=np.where(CS == 11, 12, CS)),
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
    "closed_shape": (dict(closed_sides=np.zeros(11, bool)), r"closed_sides must be bool"),
    "closed_type": (dict(closed_sides=np.zeros(12, np.int8)), r"closed_sides must be bool"),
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


@pytest.mark.parametrize("slot,node", [(1, 0), (2, 3), (3, 0), (3, -1)])
def test_a_wet_cell_has_four_different_corners(slot, node):
    """A repeated corner (a triangle in four columns) or an empty slot; the last
    wet cell touches the others only with its W and S side."""
    nodes = NODES.copy()
    nodes[3, slot] = nodes[3, node] if node >= 0 else -1
    with pytest.raises(ValueError, match=r"cell 3 has the corner nodes .* quadrilateral"):
        check_side_grid(_block(), nodes)
    dry = NODES.copy()
    dry[4, slot] = dry[4, node] if node >= 0 else -1
    check_side_grid(_block(), dry)              # a dry cell is never entered through a side


def test_a_dry_side_may_have_no_thickness():
    """Side 4 has one wet cell only: whether it is land is the reader's knowledge."""
    check_side_grid(_block_3d(side_e3=_put(VERT.side_e3, 4, 0.0)), NODES)


def test_two_sides_on_one_edge_must_both_be_closed():
    """Two different land faces may lie on one edge; two halves of an open side
    are one side with two names."""
    cs, sg, used = compact_sides(_put(POINTS, (1, W), 13), np.ones((WET, 4)), 1)
    dry = np.zeros(13, bool)
    grid = _block(cell_sides=cs, cell_side_sign=sg, side_width=np.full(len(used), 2.0),
                  closed_sides=dry)
    a, b = cs[0, E], cs[1, W]
    assert grid.n_sides == 13 and a != b
    text = (rf"cell 0 side E \(side {a}\) and cell 1 side W \(side {b}\) "
            "lie on the same edge but are two sides")
    for mask in (dry, _put(dry, a, True), _put(dry, b, True)):
        with pytest.raises(ValueError, match=text + r".*must both be closed \(closed_sides\)"):
            check_side_grid(dataclasses.replace(grid, closed_sides=mask), NODES)
    check_side_grid(dataclasses.replace(grid, closed_sides=_put(dry, [a, b], True)), NODES)
    check_side_grid(_block(closed_sides=np.ones(12, bool)), NODES)


# ---------------------------------------------------------------------------
# The cells at the coast
# ---------------------------------------------------------------------------

#: 5 x 4 cells, north at the top: # land; both flags B, ``at_side`` alone a, ``near`` alone n.
#: Only the west border is closed: every other side at the rim of the block is an open edge
COAST = ("a....",
         "B.nB.",
         "B.B#a",
         "a..a.")


def test_coast_cells():
    """The corner cells of the west border have an open side: a step out of the mesh from there
    may have gone over it.  The cell north-west of the land touches it with a corner only.
    Mutants, each red: no regard to the open sides; the rim of the mesh as the coast."""
    ny, nx = 4, 5
    j, i = np.mgrid[0:ny, 0:nx]
    flag = np.array([list(row) for row in COAST[::-1]])
    order = np.argsort((flag == "#").ravel(), kind="stable")            # the wet cells first
    j, i, flag = (a.ravel()[order] for a in (j, i, flag))
    n = ny * nx - 1
    west, south = j * (nx + 1) + i, 100 + j * nx + i
    sides, sign, used = compact_sides(np.stack([west, west + 1, south, south + nx], 1)[:n],
                                      np.ones((n, 4)), 1)
    sw = j * (nx + 1) + i
    nodes = np.stack([sw, sw + 1, sw + nx + 2, sw + nx + 1], 1)
    closed = np.isin(used, np.r_[np.arange(ny) * (nx + 1),              # the west border
                                 west[n], west[n] + 1, south[n], south[n] + nx])
    assert closed.sum() == ny + 4
    grid = SideGrid(sides, sign, np.empty(0), np.empty(0), (flag != "#").astype(np.int32), n, closed)
    check_side_grid(grid, nodes)
    at_side, near = coast_cells(grid, nodes)
    assert at_side.dtype == near.dtype == bool
    np.testing.assert_array_equal(at_side, np.isin(flag, ["a", "B"]))
    np.testing.assert_array_equal(near, np.isin(flag, ["n", "B"]))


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


# ---------------------------------------------------------------------------
# Seam, folds and an open crop: ids and signs of the canonical face points
# ---------------------------------------------------------------------------
def _side_grid_2d(ids, signs, closed=()):
    """``closed``: the side points that are closed."""
    cs, sg, used = compact_sides(ids, signs, 0)
    return SideGrid(cell_sides=cs, cell_side_sign=sg, side_width=np.empty(0), cell_area=np.empty(0),
                    cell_levels=np.ones(len(ids), np.int32), n_wet=len(ids),
                    closed_sides=np.isin(used, closed)), used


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
    wet_face = np.concatenate([a.ravel() for a in _face_min(tmask)])
    grid, used = _side_grid_2d(ids, signs, np.flatnonzero(wet_face == 0))
    check_side_grid(grid, corners)
    unknown = dataclasses.replace(grid, closed_sides=np.zeros(used.size, bool))
    if fold == "T":                                            # the two land faces beside a pivot
        with pytest.raises(ValueError, match="lie on the same edge but are two sides"):
            check_side_grid(unknown, corners)
    else:
        check_side_grid(unknown, corners)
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


@pytest.mark.parametrize("fold,halo", ORCA_LAYOUTS, ids=ORCA_IDS)
def test_the_seam_and_the_fold_have_no_open_side(fold, halo):
    """Land in places on both: every side that only one wet cell of the seam or the fold uses is
    closed, and every side that two use is open.  The open edge of this mesh is in the south.
    Mutant: ``closed_sides`` rolled by one side -> red."""
    _, flon, flat, tmask, *_ = _orca_fields(fold, halo)
    lay = canon_layout(fold)
    for j, i in ((4, 1), (5, NC), (7, 1), (lay.J, 5), (lay.J, 6), (lay.J, 15)):
        tmask[j, i] = 0.0
    tmask = nemo_cgrid_to_canonical(tmask, lay, "T")
    mesh = build_nemo_cgrid_mesh(flon, flat, tmask, layout=lay)
    s = mesh.sides
    j, i = np.divmod(mesh.reader_data.cells[:s.n_wet], lay.shape[1])
    ids = s.cell_sides[:s.n_wet][(j > 1) & ((i == 1) | (i == NC) | (j == lay.J))]
    one_cell = np.bincount(s.cell_sides[:s.n_wet].ravel(), minlength=s.n_sides)[ids] == 1
    assert one_cell.sum() >= 12 and (~one_cell).sum() >= 60
    np.testing.assert_array_equal(s.closed_sides[ids], one_cell)
    assert not s.closed_sides[s.cell_sides[:s.n_wet][j == 1, S]].any()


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
    grid, _used = _side_grid_2d(_put(ids, (e, W), unused), signs)
    with pytest.raises(ValueError, match=rf"cell {e - 1} side E .* and cell {e} side W .* two sides"):
        check_side_grid(grid, corners)


# ---------------------------------------------------------------------------
# The vertical diffusivity at the interfaces, down to the floor of every cell
# ---------------------------------------------------------------------------

ZI = np.array([0.0, 10.0, 20.0, 30.0])


def _columns(levels, floors, zw=ZI, metres="shrunk") -> SideGrid:
    """Wet cells with the given levels and floors (m), and one dry cell after them."""
    n, zw = np.array(levels), np.asarray(zw, dtype=float)
    e3 = np.r_[np.asarray(floors, dtype=float) - zw[n - 1], 0.0]
    return _block(cell_levels=np.r_[n, 0].astype(np.int32), n_wet=n.size,
                  vertical=dataclasses.replace(VERT, zw=zw, cell_bottom_e3=e3, cell_metres=metres))


def _az(sides, *columns):
    return az_at_interfaces(np.array(columns, dtype=float).T, sides, "avt", "2001-01-16")


def _at(az, sides, depth, cell=0):
    """Value and slope as the kick reads them."""
    z, floor = sides.az_columns
    return az_column_value_gradient(az, z, cell, depth, floor[cell])


def test_the_axis_of_az(tmp_path):
    """The interfaces, and one more at the deepest floor when it lies below them; the floors of
    the cells.  Mutant: a floor below the last interface by rounding makes one too -> red."""
    zw = VERT.zw
    z, floor = _block_3d().az_columns
    np.testing.assert_array_equal(z, zw)
    np.testing.assert_array_equal(floor, [16.0, 12.0, 8.0, 10.0, 0.0])
    z, _ = _columns([3, 2], [30.0 + 1e-6, 12.0]).az_columns
    np.testing.assert_array_equal(z, ZI)
    z, floor = _columns([3, 3, 2], [35.0, 40.0, 25.0]).az_columns
    np.testing.assert_array_equal(z, [0.0, 10.0, 20.0, 30.0, 40.0])
    np.testing.assert_array_equal(floor, [35.0, 40.0, 25.0, 0.0])
    z, floor = _columns([3, 2], [40.0, 12.0], metres="porous").az_columns
    np.testing.assert_array_equal(z, ZI)
    np.testing.assert_array_equal(floor, [30.0, 20.0, 0.0])
    with pytest.raises(ValueError, match="needs a 3-D SideGrid"):
        _block().az_columns

    contract._write(tmp_path, contract.Flow.uniform(0.1, 0.0), three_d=True)
    mesh = _side_reader.SideReader.load_mesh(MeshConfig(meshpath=str(tmp_path / "grid.nc")))
    z, floor = mesh.sides.az_columns
    want = cell_floor(mesh, np.arange(mesh.n_elements), np.ones(mesh.n_elements, bool))
    assert floor.tobytes() == want.tobytes() and floor.dtype == z.dtype == np.float64
    assert np.unique(floor[:mesh.sides.n_wet]).size > 1000
    assert mesh.sides.n_wet < mesh.n_elements and not floor[mesh.sides.n_wet:].any()
    assert mesh.sides.az_columns[1] is floor                    # made once


def test_az_of_a_partial_cell():
    """The line of the lowest wet layer goes to 0 at the floor and on; the number the file holds
    below the floor is not read.
    Mutants: 0 at the interface below the floor -> 0.018 at 11 m, red; the negative numbers of
    the line made 0 -> red."""
    s = _columns([2], [12.0])
    az = _az(s, [0.02, 0.02, 7.0])
    assert az.shape == (4, 2) and az.dtype == np.float64 and az.flags.c_contiguous
    np.testing.assert_allclose(az[:, 0], [0.02, 0.02, -0.08, -0.18], rtol=1e-14)
    np.testing.assert_allclose(_at(az, s, 11.0), (0.01, -0.01), rtol=1e-14)
    for depth in (12.0, 13.0):
        np.testing.assert_allclose(_at(az, s, depth), (0.0, -0.01), rtol=1e-14, atol=1e-17)
    assert _at(az, s, 10.0) == (0.02, 0.0)                      # the segment above


def test_az_of_a_thick_bottom_cell():
    """The floor lies in the layer below the lowest wet one: the line goes through both.
    Mutant: the second interface below the floor's layer top left at 0 -> 0.006 at 24 m, red."""
    s = _columns([2], [25.0])
    az = _az(s, [0.05, 0.03, 7.0])
    np.testing.assert_allclose(az[:, 0], [0.05, 0.03, 0.01, -0.01], rtol=1e-13)
    np.testing.assert_allclose(_at(az, s, 15.0), (0.02, -0.002), rtol=1e-13)
    np.testing.assert_allclose(_at(az, s, 24.0), (0.002, -0.002), rtol=1e-13)
    np.testing.assert_allclose(_at(az, s, 25.0), (0.0, -0.002), rtol=1e-13, atol=1e-15)


def test_az_of_a_last_layer_thicker_than_the_table():
    """The deepest floor is an interface of its own.
    Mutant: the interfaces of the table alone -> (0.01, -0.001) at all three depths, red."""
    s = _columns([3, 1], [40.0, 8.0])
    az = _az(s, [0.04, 0.03, 0.02], [0.05, 7.0, 7.0])
    np.testing.assert_array_equal(s.az_columns[0], [0.0, 10.0, 20.0, 30.0, 40.0])
    np.testing.assert_allclose(az[:, 0], [0.04, 0.03, 0.02, 0.01, 0.0], rtol=1e-13)
    for depth, value in ((35.0, 0.005), (39.0, 0.001), (40.0, 0.0)):
        np.testing.assert_allclose(_at(az, s, depth), (value, -0.001), rtol=1e-13, atol=1e-17)
    assert az.shape == (5, 3) and np.isfinite(az).all()
    np.testing.assert_allclose(_at(az, s, 4.0, cell=1), (0.025, -0.00625), rtol=1e-13)


def test_az_of_a_full_cell():
    """Exactly 0 at the floor, in the last layer of the table too; 0 in dry cells.
    Mutant: ``A - A * ((z - t) * (1 / (b - t)))`` -> 1e-18 and more in the layer of 49 m, red."""
    zw = np.array([0.0, 3.0, 52.0, 101.0])
    s = _columns([1, 2, 3], zw[1:], zw=zw)
    az = _az(s, *np.random.default_rng(0).uniform(1e-5, 1e-1, (3, 3)))
    assert [az[n, n - 1] for n in (1, 2, 3)] == [0.0, 0.0, 0.0]
    assert (az[:, :3][np.arange(4)[:, None] < [1, 2, 3]] > 0).all()
    assert not az[:, 3].any()


def test_both_row_counts_give_one_field():
    rows = np.random.default_rng(1).uniform(0.0, 0.1, (4, 2))
    for floors in ([30.0, 12.0], [40.0, 12.0]):                 # without and with one interface more
        s = _columns([3, 2], floors)
        np.testing.assert_array_equal(az_at_interfaces(rows, s, "avt", "r"),
                                      az_at_interfaces(rows[:3], s, "avt", "r"))
        for bad in (rows[:2], np.r_[rows, rows[:1]], rows[:, :1]):
            with pytest.raises(ValueError) as err:
                az_at_interfaces(bad, s, "avt", "r")
            assert str(err.value) == (f"diffusion.var_az='avt' has shape {bad.shape}, the cells "
                                      "need (3, 2) or (4, 2)")


def test_az_values_are_checked_before_the_line():
    s = _columns([3, 2, 2], [30.0, 12.0, 20.0])
    good = np.full((3, 3), 0.02)
    a = _put(good, (1, 0), -1e-5)
    a[2, 1:] = np.nan, -np.inf                                  # below the floors: not read
    az = az_at_interfaces(a, s, "avt", "2001-01-16")
    assert az[1, 0] == 0.0 and np.isfinite(az).all()
    np.testing.assert_allclose(az[2:, 1], [-0.08, -0.18], rtol=1e-14)
    low = az_at_interfaces(_put(good, (2, 0), -1e-5), s, "avt", "r")    # the top of the lowest layer
    assert not low[2:, 0].any()
    bad = _put(good, (0, 0), np.nan)
    bad[:2, 2] = np.inf
    with pytest.raises(ValueError) as err:
        az_at_interfaces(bad, s, "avt", "2001-01-16")
    assert str(err.value) == ("diffusion.var_az='avt': 2 wet cells have no value at an interface "
                              "above their sea floor in 2001-01-16")
