"""The readers of the tidal atlases, on made-up files."""
import netCDF4
import numpy as np
import pytest

from kelp.readers.maps import Box, box_of
from kelp.readers.tides import ATLASES, read_atlas

from ._tides_files import write_fes, write_tpxo, write_tpxo10

GLOBE = Box(-180.0, 360.0, -90.0, 90.0)


def east(con, x, y):
    return {"m2": 0.5, "k1": 0.2}[con] * np.exp(-1j * np.radians(x + 40.0)) * np.cos(np.radians(y))


def north(con, x, y):
    return {"m2": 0.3, "k1": 0.1}[con] * np.exp(-1j * np.radians(2.0 * x - 70.0))


def constants(grid, k=0):
    return grid.z[..., 2 * k] + 1j * grid.z[..., 2 * k + 1]


@pytest.fixture(params=["fes2014", "tpxo9_atlas", "tpxo10"])
def atlas(request, tmp_path):
    write = {"fes2014": write_fes, "tpxo9_atlas": write_tpxo, "tpxo10": write_tpxo10}[request.param]
    return request.param, write


@pytest.mark.parametrize("box", [GLOBE, Box(20.0, 40.0, -31.0, 22.0), Box(-22.0, 40.0, 10.0, 52.0)],
                         ids=["globe", "box", "across zero"])
def test_the_constants_come_back(atlas, tmp_path, box):
    name, write = atlas
    write(tmp_path / "a", ("m2", "k1"), east, north)
    got = read_atlas(name, tmp_path / "a", ("k1", "m2"), box, box)
    assert got.constituents == ("k1", "m2")
    for g, field in ((got.east, east), (got.north, north)):
        assert g.z.dtype == np.float32 and g.z.shape == (g.lat.size, g.lon.size, 4)
        assert np.all(np.diff(g.lon) > 0) and np.all(np.diff(g.lat) > 0)
        x, y = np.meshgrid(g.lon, g.lat)
        for k, con in enumerate(got.constituents):
            np.testing.assert_allclose(constants(g, k), field(con, x, y), atol=2e-6)
        if box is GLOBE:
            assert g.periodic and g.lon.size == 72
        else:
            assert not g.periodic and g.lon.size < 14
            assert g.lon[0] <= box.west + 360.0 * round((g.lon[0] - box.west) / 360.0) + 1e-9
            assert g.lon[-1] - g.lon[0] >= box.width


def test_land_has_no_value(atlas, tmp_path):
    name, write = atlas
    write(tmp_path / "a", ("m2",), east, north, dry=lambda x, y: x % 360.0 < 100.0)
    got = read_atlas(name, tmp_path / "a", ("m2",), GLOBE, GLOBE)
    for g in (got.east, got.north):
        land = np.broadcast_to((g.lon % 360.0 < 100.0)[None, :], g.z.shape[:2])
        np.testing.assert_array_equal(np.isnan(g.z).all(axis=2), land)
        np.testing.assert_array_equal(np.isnan(g.z).any(axis=2), land)


def test_transport_is_divided_by_the_depth_of_its_own_node(tmp_path):
    depth = lambda x, y: 20.0 + 0.5 * x + (y + 95.0)            # noqa: E731
    write_tpxo(tmp_path / "a", ("m2",), east, north, depth=depth)
    got = read_atlas("tpxo9_atlas", tmp_path / "a", ("m2",), GLOBE, GLOBE)
    for g, field in ((got.east, east), (got.north, north)):
        x, y = np.meshgrid(g.lon, g.lat)
        np.testing.assert_allclose(constants(g), field("m2", x, y), atol=2e-6)
    assert got.north.lon[0] - got.east.lon[0] == pytest.approx(2.5, abs=1e-5)


def test_a_missing_constituent_names_those_there(atlas, tmp_path):
    name, write = atlas
    """The names it can use, not every file: KELP does not know ``m1``."""
    write(tmp_path / "a", ("m2", "k1", "m1"), lambda c, x, y: 0.1, lambda c, x, y: 0.1)
    with pytest.raises(ValueError, match=r"modules\.tides: constituents: no file for p1, k2 .*valid here: k1, m2$"):
        read_atlas(name, tmp_path / "a", ("m2", "p1", "k2"), GLOBE, GLOBE)


def test_all_constituents_of_the_folder(atlas, tmp_path):
    """Without a list every constituent KELP knows is read, the others are named, and each file is listed once.
    Mutant: a fixed list -> red."""
    from kelp.readers.tides import atlas_files
    name, write = atlas
    write(tmp_path / "a", ("m1", "s1", "m6", "m2"), lambda c, x, y: 0.1 + 0j, lambda c, x, y: 0.2j)
    got = read_atlas(name, tmp_path / "a", None, GLOBE, GLOBE)
    assert got.constituents == ("m2", "m6", "s1") and got.unknown == ("m1",)
    assert got.east.z.shape[2] == 6
    files = atlas_files(name, tmp_path / "a", None)
    assert files == got.files and len(set(files)) == len(files)
    write(tmp_path / "b", ("m1",), lambda c, x, y: 0.1 + 0j, lambda c, x, y: 0.2j)
    with pytest.raises(ValueError, match="no file for any constituent KELP knows"):
        read_atlas(name, tmp_path / "b", None, GLOBE, GLOBE)


def test_a_folder_that_is_not_the_atlas(atlas, tmp_path):
    name, _write = atlas
    with pytest.raises(ValueError, match="modules.tides: path: .* does not exist"):
        read_atlas(name, tmp_path / "none", ("m2",), GLOBE, GLOBE)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="modules.tides: path: .* holds no currents of"):
        read_atlas(name, tmp_path / "empty", ("m2",), GLOBE, GLOBE)


def test_other_units_are_refused(tmp_path):
    write_fes(tmp_path / "a", ("m2",), east, north)
    with netCDF4.Dataset(tmp_path / "a" / "eastward_velocity" / "m2.nc", "a") as d:
        d["Ua"].units = "m/s"
    with pytest.raises(ValueError, match="Ua is in 'm/s'; .* 'cm/s'"):
        read_atlas("fes2014", tmp_path / "a", ("m2",), GLOBE, GLOBE)


def test_a_cut_out_that_does_not_reach_the_mesh(tmp_path):
    write_fes(tmp_path / "a", ("m2",), east, north, lon=np.arange(-20.0, 11.0), lat=np.arange(40.0, 61.0))
    inside = box_of(np.array([-3.0, 5.0]), np.array([45.0, 50.0]))
    got = read_atlas("fes2014", tmp_path / "a", ("m2",), inside, inside)
    x, y = np.meshgrid(got.east.lon, got.east.lat)
    np.testing.assert_allclose(constants(got.east), east("m2", x, y), atol=2e-6)
    far = box_of(np.array([100.0, 110.0]), np.array([45.0, 50.0]))
    with pytest.raises(ValueError, match="has no value over the mesh"):
        read_atlas("fes2014", tmp_path / "a", ("m2",), far, far)


def test_the_atlases_state_their_source():
    assert set(ATLASES) == {"fes2014", "tpxo9_atlas", "tpxo10"}
    for info in ATLASES.values():
        assert "doi:" in info.citation and info.title


def test_a_node_that_is_land_for_one_constituent(tmp_path):
    """In the files of FES2014 one node is land for some constituents and sea for others: it is land for the
    sum, which is never not a number."""
    write_fes(tmp_path, ("m2",), lambda c, x, y: 0.3 + 0j, lambda c, x, y: 0.1j)
    write_fes(tmp_path, ("m4",), lambda c, x, y: 0.02 + 0j, lambda c, x, y: 0.01j,
              dry=lambda x, y: (x == 10.0) & (y == 40.0))
    a = read_atlas("fes2014", tmp_path, ("m2", "m4"), Box(0.0, 20.0, 30.0, 50.0), Box(0.0, 20.0, 30.0, 50.0))
    for grid in (a.east, a.north):
        j, i = int(np.flatnonzero(grid.lat == 40.0)[0]), int(np.flatnonzero(grid.lon == 10.0)[0])
        assert np.isnan(grid.z[j, i]).all()
        assert np.isnan(grid.z).any(axis=2).sum() == 1
