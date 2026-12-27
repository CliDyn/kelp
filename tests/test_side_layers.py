"""The questions the types of ``SideGrid.vertical`` answer about their layers, and that nobody else
reads their tables."""
import ast
from pathlib import Path

import numpy as np
import pytest

import kelp
from kelp.core.side_grid import ZLevelSides

SRC = Path(kelp.__file__).resolve().parent
#: the tables of the z-levels
TABLES = {"zw", "cell_bottom_e3", "side_kb", "side_e3"}
#: the readers that make them
MAKERS = ("readers/_raster.py", "readers/nemo/", "readers/mitgcm/", "readers/oceananigans/",
          "readers/lonlat_centre/", "readers/mom6/")


def test_only_the_type_knows_its_tables():
    """An attribute of a type of layers read outside ``core/side_grid.py``: the place would take the
    depths of one form of layers for those of all.  Ask the type instead."""
    found = []
    for path in sorted(SRC.rglob("*.py")):
        name = path.relative_to(SRC).as_posix()
        if name == "core/side_grid.py" or name.startswith(MAKERS):
            continue
        found += [f"{name}:{node.lineno} .{node.attr}" for node in ast.walk(ast.parse(path.read_text()))
                  if isinstance(node, ast.Attribute) and node.attr in TABLES]
    assert not found


def _z_levels(metres="shrunk"):
    """Layers of 10, 20 and 30 m.  Cells: 2 levels, the second 5 m; 3 levels, the last 34 m, thicker
    than its layer; dry.  Sides: 5 m at level 1; closed at level 2; whole layers."""
    return ZLevelSides(np.array([0.0, 10.0, 30.0, 60.0]), np.array([5.0, 34.0, 0.0]),
                       np.array([1, 2, -1], np.int32), np.array([5.0, 0.0, 0.0]), metres)


E, LEVELS = np.arange(3), np.array([2, 3, 0])


@pytest.mark.parametrize("metres", ["shrunk", "porous"])
def test_z_levels_by_hand(metres):
    zl = _z_levels(metres)
    own = [5.0, 34.0] if metres == "shrunk" else [20.0, 30.0]
    assert zl.n_layers == 3 and zl.n_sides == 3 and zl.nominal is zl.zw is zl.common_axis("a test")
    np.testing.assert_array_equal(zl.top(np.array([0, 2]), E[:2]), [0.0, 30.0])
    np.testing.assert_array_equal([zl.thickness(k, E, LEVELS) for k in range(3)],
                                  [[10, 10, 10], [own[0], 20, 20], [30, own[1], 30]])
    np.testing.assert_array_equal([zl.thickness(k, E, LEVELS, true=True) for k in range(3)],
                                  [[10, 10, 10], [5, 20, 20], [30, 34, 30]])
    np.testing.assert_array_equal(zl.floor(E, LEVELS), [10 + own[0], 30 + own[1], 0])
    np.testing.assert_array_equal(zl.floor(E, LEVELS, true=True), [15, 64, 0])
    np.testing.assert_array_equal([zl.side_thickness(k) for k in range(3)],
                                  [[10, 10, 10], [5, 20, 20], [30, 0, 30]])
    np.testing.assert_array_equal(zl.open_levels(np.array([3, 3, 2])), [2, 2, 2])


def test_levels_and_depths_of_z_levels():
    """Water below the reference layer of a thicker cell belongs to that cell; a level at or below
    the floor gives no depth above it.  Mutant: the rule of the thicker cell left out."""
    zl = ZLevelSides(np.array([0.0, 10.0, 30.0, 60.0]), np.array([5.0, 26.0]), np.full(1, -1, np.int32),
                     np.zeros(1), "shrunk")
    cell, levels = np.array([0, 0, 1, 1, 1]), np.full(5, 2)
    z = np.array([12.5, 40.0, 23.0, 31.0, 36.0])
    s = zl.level_of(z, cell, levels)
    np.testing.assert_allclose(s, [1.5, 2 + 10 / 30, 1.5, 1 + 21 / 26, 2 + 6 / 30], rtol=1e-15)
    np.testing.assert_allclose(zl.depth_of(s, cell, levels), z, rtol=1e-15)
    assert zl.depth_of(np.array([2.0]), cell[-1:], levels[-1:]) == 36.0


def test_the_thinnest_layer_of_z_levels():
    """Of the layers of the wet cells that overlap the range, those that move at their least."""
    zl, lev = _z_levels(), LEVELS[:2]
    assert [zl.thinnest(*r, lev) for r in ((0, 100), (0, 9), (16, 29), (61, 70), (64, 70))] == [
        5, 10, 20, 34, np.inf]
    assert zl.thinnest(0.0, 100.0, lev, least=0.5) == 2.5
    assert zl.thinnest(14.0, 29.0, lev, least=0.5) == 10.0      # the cell of 15 m ends at 7.5 m
