"""Sampling a map at particles (``numerics/map_sampling.py``): the centre value, and the
least value under a disc against a search of every cell."""
from __future__ import annotations

import numpy as np
import pytest

from kelp.core.config import MapConfig
from kelp.numerics.map_sampling import map_centre, map_least
from kelp.readers.maps import Box, LonLatMap, box_of, load_bed
from kelp.statistics.fields import bilinear
from tests._map_file import centres, write

M = 111120.0


def _map(lon, lat, data, periodic=False):
    return LonLatMap("bed", "", "z", np.asarray(lon, float), np.asarray(lat, float),
                     np.asarray(data, np.float32), periodic, Box(-180.0, 360.0, -90.0, 90.0))


def _noise(lon, lat, periodic, holes=0.1, seed=1):
    rng = np.random.default_rng(seed)
    data = rng.uniform(1.0, 500.0, (len(lat), len(lon)))
    data[rng.random(data.shape) < holes] = np.nan
    return _map(lon, lat, data, periodic)


def _every_cell(m, lon, lat, radius):
    """The same rule by the distance to every cell centre."""
    out = map_centre(m, lon, lat)
    x, y = np.meshgrid(np.radians(m.lon), np.radians(m.lat))
    for p in range(lon.size):
        a, b = np.radians(lon[p]), np.radians(lat[p])
        h = np.sin((y - b) / 2) ** 2 + np.cos(y) * np.cos(b) * np.sin((x - a) / 2) ** 2
        distance = 2.0 * np.degrees(np.arcsin(np.sqrt(np.clip(h, 0, 1)))) * M
        cells = m.data[(distance <= radius[p]) & np.isfinite(m.data)]
        if cells.size:
            out[p] = np.nanmin([out[p], cells.min()])
    return out


GLOBE = dict(lon=centres(-180, 180, 1), lat=centres(-90, 90, 1), periodic=True)
REGION = dict(lon=centres(300, 330, 0.25), lat=centres(-70, -50, 0.25), periodic=False)


@pytest.mark.parametrize("grid, lon, lat, radius", [
    (GLOBE, (-180, 180), (-90, 90), (0, 9e5)),
    (GLOBE, (175, 185), (-60, 60), (0, 5e5)),
    (GLOBE, (-540, 540), (-60, 60), (0, 5e5)),
    (GLOBE, (-180, 180), (89.9, 89.9), (0, 5e5)),
    (GLOBE, (-180, 180), (-90, -88), (0, 3e5)),
    (GLOBE, (-180, 180), (-90, 90), (9e6, 3e7)),
    (REGION, (-62, -28), (-72, -48), (0, 1e5)),
    (REGION, (-55, -35), (-68, -52), (0, 1e4)),
], ids=["globe", "date_line", "branches", "89.9N", "south_pole", "half_a_globe", "over_the_edge",
        "under_a_cell"])
def test_least_against_every_cell(grid, lon, lat, radius):
    """The least value is the one found by the distance to every cell centre.

    Mutants, each red: the second row segment (``east - 360``) left out (date line); the row
    test ``left >= room`` left out (poles: a division by a cosine near 0); the half width
    without ``cos`` of the row (globe).
    """
    rng = np.random.default_rng(7)
    n = 300
    m = _noise(grid["lon"], grid["lat"], grid["periodic"])
    x, y, r = rng.uniform(*lon, n), rng.uniform(*lat, n), rng.uniform(*radius, n)
    found = map_least(m, x, y, r)
    np.testing.assert_array_equal(found, _every_cell(m, x, y, r))
    order = rng.permutation(n)
    np.testing.assert_array_equal(map_least(m, x[order], y[order], r[order]), found[order])


def test_radius_zero_is_the_centre():
    """Radius 0, or one below the distance to the next centre, gives the bilinear value of
    the statistics fields."""
    m = _noise(**REGION, holes=0.0)
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-59, -31, 50), rng.uniform(-69, -51, 50)
    centre = map_centre(m, x, y)
    np.testing.assert_array_equal(centre, bilinear(m.data, m.lon, m.lat, False, x, y))
    np.testing.assert_array_equal(map_least(m, x, y, np.zeros(50)), centre)
    assert map_least(m, np.array([-49.75]), np.array([-60.0]), np.array([100.0])) == \
        map_centre(m, np.array([-49.75]), np.array([-60.0]))


def test_a_row_at_the_radius():
    """A centre exactly at the radius counts, on the south side too.

    Mutant: the search begun one row later -> red."""
    lat = np.arange(-4.0, 5.0)
    data = np.full((9, 9), 100.0)
    data[2, 4] = 7.0                            # 2 degrees south of (0, 0)
    m = _map(np.arange(-4.0, 5.0), lat, data)
    zero, step = np.zeros(1), np.array([2.0])
    assert map_least(m, zero, zero, step * M).tolist() == [7.0]
    assert map_least(m, zero, zero, step * M * 0.999).tolist() == [100.0]


def test_nothing_found():
    """NaN off the map, among cells without a value and at a position that is no number; one
    cell with a value within the radius is enough.

    Mutant: the least value started from infinity -> red (inf in place of NaN).
    """
    data = np.full((40, 40), np.nan)
    data[20, 25] = 30.0
    m = _map(centres(0, 4, 0.1), centres(0, 4, 0.1), data)
    x = np.array([2.05, 2.05, 200.0, np.nan])
    y = np.array([2.05, 2.05, 2.0, 2.0])
    r = np.array([0.4 * M, 0.6 * M, 1e5, 1e5])
    np.testing.assert_array_equal(map_least(m, x, y, r), [np.nan, 30.0, np.nan, np.nan])
    assert np.isnan(map_centre(m, x, y)).all()


def test_over_a_mesh_with_velocities_on_its_sides(tmp_path):
    """The map is read around the cells of a mesh whose velocities sit on the cell sides, and
    sampled where a particle is: two points in one cell find two depths.

    Mutant: the sample taken at the centre of the cell -> red (one depth in both).
    """
    from types import SimpleNamespace
    from tests._side_reader import SideReader
    from tests.test_side_reader_contract import Flow, _write
    _write(tmp_path, Flow.uniform(0.1, 0.0))
    mesh = SideReader.load_mesh(SimpleNamespace(
        meshpath=str(tmp_path / "grid.nc"), rotation=None, crop_bbox=None))
    assert mesh.sides is not None
    box = box_of(mesh.nodes_lon, mesh.nodes_lat)
    path = write(tmp_path / "bed.nc", centres(-180, 180, 0.05), centres(-20, 20, 0.05),
                 lambda lon, lat: 500.0 + 40.0 * lon + 7.0 * lat, positive="down")
    m = load_bed(MapConfig("bed", path, "z"), box)
    corners = mesh.elem_nodes[0]
    clon, clat = mesh.nodes_lon[corners].mean(), mesh.nodes_lat[corners].mean()
    x = 0.7 * mesh.nodes_lon[corners[[0, 2]]] + 0.3 * clon
    y = 0.7 * mesh.nodes_lat[corners[[0, 2]]] + 0.3 * clat
    found = map_centre(m, x, y)
    np.testing.assert_allclose(found, 500.0 + 40.0 * x + 7.0 * y, rtol=1e-6)
    assert abs(found[1] - found[0]) > 0.1
