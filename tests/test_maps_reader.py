"""Reading a map (``readers/maps.py``): the grid of the file, the part over the mesh, the
sign and the units of a bed, and what is refused."""
from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import MapConfig
from kelp.readers.maps import Box, box_of, load_bed, load_map
from tests._map_file import centres, write

BOX = Box(-52.0, 4.0, -66.0, -64.0)


def _relief(lon, lat):
    """A value that names its place, on any branch of longitude."""
    return np.round(((lon + 180.0) % 360.0) * 10.0) + np.round((lat + 90.0) * 10.0) / 4096.0


def _at(found, value=_relief):
    """The values the file has at the centres of ``found``."""
    return value(*np.meshgrid(found.lon, found.lat)).astype(np.float32)


def _spec(path, **kw):
    return MapConfig("bed", str(path), kw.pop("variable", "z"), **kw)


# --- the box ---

@pytest.mark.parametrize("lon, lat, box", [
    ([-51.0, -49.0], [-65.0, -64.0], (-52.0, 4.0, -66.0, -63.0)),
    ([309.0, 311.0], [-65.0, -64.0], (-52.0, 4.0, -66.0, -63.0)),
    ([359.0, 1.0], [0.0, 1.0], (-2.0, 4.0, -1.0, 2.0)),
    ([170.0, -170.0], [0.0, 1.0], (169.0, 22.0, -1.0, 2.0)),
    ([-170.0, 170.0, 60.0], [0.0, 1.0, 1.0], (59.0, 132.0, -1.0, 2.0)),
    ([-100.0, 0.0, 100.0], [0.0, 1.0, 1.0], (-180.0, 360.0, -1.0, 2.0)),
    ([0.0, 90.0, 180.0, 270.0], [88.0] * 4, (-180.0, 360.0, 87.0, 89.0)),
    ([10.0, 12.0], [89.5, 88.0], (-180.0, 360.0, 87.0, 90.0)),
    ([10.0, 12.0], [-86.0, -80.0], (-180.0, 360.0, -87.0, -79.0)),
])
def test_box(lon, lat, box):
    """The points and one degree more, also across the date line; the whole circle for more than
    half of it or at a pole.

    Mutants: the longitudes not taken from 0 to 360 -> red (the whole circle at the date line);
    no whole circle for a wide box -> red; none at the south pole -> red."""
    assert box_of(np.array(lon), np.array(lat)) == pytest.approx(box)


def test_box_with_a_reach():
    """``reach`` metres on every side, in longitude at the latitude where a degree is shortest.

    Mutant: the same degrees in longitude as in latitude -> red."""
    box = box_of(np.array([10.0, 12.0]), np.array([-70.0, -60.0]), reach=2.0 * 111120.0)
    wide = 2.0 / np.cos(np.deg2rad(72.0))
    assert box == pytest.approx((10.0 - wide, 2.0 + 2.0 * wide, -72.0, -58.0))
    assert box_of(np.array([10.0]), np.array([0.0]), reach=1.0) == (9.0, 2.0, -1.0, 1.0)


# --- the grid of the file ---

@pytest.mark.parametrize("lon", [centres(-180, 180, 0.5), centres(0, 360, 0.5),
                                 np.arange(-180.0, 180.1, 0.5), centres(-60, -40, 0.5),
                                 centres(300, 320, 0.5), centres(0, 360, 0.5)[::-1],
                                 np.arange(-180.0, 180.1, 0.5)[::-1]],
                         ids=["180", "360", "repeated_column", "region", "region_360", "west",
                              "west_repeated"])
@pytest.mark.parametrize("south_first", [True, False])
@pytest.mark.parametrize("suffix", ["nc", "zarr"])
def test_the_part_over_the_box(tmp_path, lon, south_first, suffix):
    """Only the box and the next cell on every side are held, each value at its own place,
    whatever the direction and the branch of the axes.

    Mutants: the slice of a descending axis taken from its start -> red (values of other
    places); the repeated column of a descending axis not counted -> red (one column aside).
    """
    lat = centres(-90, 90, 0.5)
    path = write(tmp_path / f"bed.{suffix}", lon, lat if south_first else lat[::-1], _relief)
    found = load_map(_spec(path), BOX)
    assert found.data.dtype == np.float32 and not found.periodic
    assert (np.diff(found.lon) > 0).all() and (np.diff(found.lat) > 0).all()
    east = (found.lon + 180.0) % 360.0 - 180.0
    assert east[0] <= -52.0 < east[1] and east[-2] < -48.0 <= east[-1]
    assert found.lat[0] <= -66.0 < found.lat[1] and found.lat[-2] < -64.0 <= found.lat[-1]
    np.testing.assert_array_equal(found.data, _at(found))


def test_only_the_box_is_read(tmp_path, monkeypatch):
    """No more cells are taken from the file than those over the box.

    Mutant: ``da.values[...]`` in place of ``da[...].values`` -> red (the whole variable).
    """
    path = write(tmp_path / "bed.nc", centres(-180, 180, 0.5), centres(-90, 90, 0.5), _relief)
    sizes = []
    values = xr.DataArray.values.fget
    monkeypatch.setattr(xr.DataArray, "values", property(
        lambda self: sizes.append(self.size) or values(self)))
    found = load_map(_spec(path), BOX)
    assert max(sizes) == 720 and found.data.size < 100


def test_the_full_circle(tmp_path):
    """A box over the seam of the axis takes every column, and the map is periodic; a region
    in the file that covers both ends of the box is kept in one piece.

    Mutants: the seam not asked for -> red (a box that ends between the last and the first column);
    a repeated column kept -> red (721)."""
    path = write(tmp_path / "globe.nc", centres(0, 360, 0.5), centres(-90, 90, 0.5), _relief)
    for box in (Box(-2.0, 4.0, 0.0, 1.0), Box(-2.0, 2.1, 0.0, 1.0),
                Box(-180.0, 360.0, 0.0, 1.0)):
        found = load_map(_spec(path), box)
        assert found.periodic and found.lon.size == 720
    path = write(tmp_path / "twice.nc", np.arange(-180.0, 180.1, 0.5), centres(-90, 90, 0.5),
                 _relief)
    found = load_map(_spec(path), Box(-180.0, 360.0, 0.0, 1.0))
    assert found.periodic and found.lon.size == 720
    np.testing.assert_array_equal(found.data, _at(found))
    path = write(tmp_path / "gap.nc", centres(10, 350, 0.5), centres(-90, 90, 0.5), _relief)
    for box, size in ((Box(-20.0, 40.0, 0.0, 1.0), 680), (Box(-20.0, 25.0, 0.0, 1.0), 21),
                      (Box(5.0, 10.0, 0.0, 1.0), 11), (Box(-180.0, 360.0, 0.0, 1.0), 680)):
        found = load_map(_spec(path), box)
        assert not found.periodic and found.lon.size == size
        np.testing.assert_array_equal(found.data, _at(found))


def test_longitude_first(tmp_path):
    """A file with the dimensions ``(lon, lat)`` is read as ``(lat, lon)``.

    Mutant: the variable not transposed -> red."""
    lon, lat = centres(-60, -40, 0.5), centres(-70, -60, 0.5)
    path = write(tmp_path / "bed.nc", lon, lat, _relief(*np.meshgrid(lon, lat)).T,
                 dims=("lon", "lat"))
    found = load_map(_spec(path), BOX)
    np.testing.assert_array_equal(found.data, _at(found))


def test_a_map_beside_the_mesh(tmp_path):
    """The margin of the box is no part of the mesh: a map that covers the margin alone is refused.

    Mutant: the wider box asked for -> red (accepted, and no berg ever over the map)."""
    lat = centres(-70, -60, 0.1)
    path = write(tmp_path / "bed.nc", centres(-47.8, -40, 0.1), lat, _relief)
    wide = Box(-53.0, 6.0, -67.0, -63.0)
    assert load_map(_spec(path), wide).data.size
    with pytest.raises(ValueError, match="has no cell over the mesh .lon -52.00 to -48.00"):
        load_map(_spec(path), wide, BOX)
    path = write(tmp_path / "north.nc", centres(-60, -40, 0.5), lat + 6.5, _relief)
    with pytest.raises(ValueError, match="has no cell over the mesh"):
        load_map(_spec(path), wide, BOX)


def test_a_coarse_map(tmp_path):
    """A box between two centres still has a cell on every side of it; one at the edge of the
    map has two rows and two columns.

    Mutant: ``_around`` without its least size -> red (one row).
    """
    path = write(tmp_path / "bed.nc", centres(-180, 180, 10), centres(-90, 90, 10), _relief)
    found = load_map(_spec(path), Box(-54.0, 1.0, -64.0, -63.0))
    assert found.lon.tolist() == [-55.0, -45.0] and found.lat.tolist() == [-65.0, -55.0]
    path = write(tmp_path / "part.nc", centres(-50, 0, 10), centres(-60, 0, 10), _relief)
    found = load_map(_spec(path), Box(-49.0, 4.0, -58.0, -55.0))
    assert found.data.shape == (2, 2)


def test_values_of_the_file(tmp_path):
    """Packing and fill values are decoded; an infinite value is no value; one record of a
    time axis and a dimension of size 1 are dropped."""
    lon, lat = centres(-60, -40, 1), centres(-70, -60, 1)
    v = np.full((1, 1, lat.size, lon.size), 200, dtype=np.int16)
    v[0, 0, 3, 4], v[0, 0, 5, 6] = -999, 40
    path = write(tmp_path / "bed.nc", lon, lat, v, dims=("time", "band", "lat", "lon"),
                 fill=np.int16(-999), scale_factor=0.5, add_offset=10.0)
    found = load_map(_spec(path), Box(-60.0, 20.0, -70.0, -60.0))
    assert np.isnan(found.data[3, 4]) and found.data[5, 6] == 30.0 and found.data[0, 0] == 110.0
    w = np.full((lat.size, lon.size), 7.0)
    w[0, 0] = np.inf
    path = write(tmp_path / "inf.nc", lon, lat, w)
    found = load_map(_spec(path), Box(-60.0, 20.0, -70.0, -60.0))
    assert np.isnan(found.data[0, 0]) and np.isfinite(found.data).sum() == w.size - 1


def test_named_coordinates(tmp_path):
    """Coordinates without attributes are found by ``lon_name`` and ``lat_name``."""
    path = write(tmp_path / "bed.nc", centres(-60, -40, 1), centres(-70, -60, 1), _relief)
    with xr.open_dataset(path) as ds:
        plain = ds.load().rename(lon="x", lat="y")
    for n in ("x", "y"):
        plain[n].attrs.clear()
    plain.to_netcdf(tmp_path / "plain.nc")
    with pytest.raises(ValueError, match="data.maps.bed: cannot find the longitude coordinate "
                                         ".*; set lon_name"):
        load_map(_spec(tmp_path / "plain.nc"), BOX)
    found = load_map(_spec(tmp_path / "plain.nc", lon_name="x", lat_name="y"), BOX)
    np.testing.assert_array_equal(found.data, _at(found))


@pytest.mark.parametrize("case, said", [
    ("time", "data.maps.bed: z has 2 records in time ('time') in .*; a map has one: a field "
     "that changes in time is a stream (data.aux_streams)"),
    ("record", "data.maps.bed: z has 2 records in time ('record') in "),
    ("class", "data.maps.bed: z: dimension 'class' of size 2 in .* is neither latitude nor "
     "longitude; give a file with one value of it"),
    ("curvilinear", "data.maps.bed: .* has 2-D latitude or longitude coordinates .*: a "
     "curvilinear grid, which a map does not read in this version"),
    ("rotated", "data.maps.bed: z: grid_mapping 'rotated_latitude_longitude' in .*; a map reads "
     "only latitude_longitude grids"),
    ("variable", "data.maps.bed: variable 'depth' is not in .*; valid: z"),
    ("missing", "data.maps.bed: cannot open "),
    ("elsewhere", "data.maps.bed: .* has no cell over the mesh (lon -52.00 to -48.00, lat "
     "-66.00 to -64.00); it covers lon 0.50 to 19.50, lat -69.50 to -60.50"),
    ("north", "data.maps.bed: .* has no cell over the mesh"),
])
def test_refused(tmp_path, case, said):
    import re
    lon, lat = centres(-60, -40, 1), centres(-70, -60, 1)
    path = tmp_path / "bed.nc"
    if case in ("time", "class"):
        write(path, lon, lat, np.zeros((2, lat.size, lon.size)), dims=(case, "lat", "lon"))
    elif case == "record":
        write(path, lon, lat, np.zeros((2, lat.size, lon.size)), dims=(case, "lat", "lon"))
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        ds[case] = (case, [0.0, 1.0], {"standard_name": "time"})
        ds.to_netcdf(path)
    elif case == "curvilinear":
        x, y = np.meshgrid(lon, lat)
        xr.Dataset({"z": (("j", "i"), x)}, coords={
            "lon": (("j", "i"), x, {"units": "degrees_east"}),
            "lat": (("j", "i"), y, {"units": "degrees_north"})}).to_netcdf(path)
    elif case == "rotated":
        write(path, lon, lat, _relief, grid_mapping="pole")
        with xr.open_dataset(path, decode_coords=False) as ds:
            ds = ds.load()
        ds["pole"] = ((), 0, {"grid_mapping_name": "rotated_latitude_longitude"})
        ds.to_netcdf(path)
    elif case == "elsewhere":
        write(path, centres(0, 20, 1), lat, _relief)
    elif case == "north":
        write(path, lon, lat + 100.0, _relief)
    elif case == "variable":
        write(path, lon, lat, _relief)
    spec = _spec(path, variable="depth") if case == "variable" else _spec(path)
    pattern = ".*".join(re.escape(part) for part in said.split(".*"))
    with pytest.raises(ValueError, match=pattern):
        load_map(spec, BOX)


# --- a bed ---

@pytest.mark.parametrize("sign, positive, attr", [
    (-1.0, "up", None), (-1.0, None, "up"), (-1.0, None, " UP "), (1.0, "down", None),
    (1.0, None, "down"), (1.0, None, "Down")])
def test_the_sign_of_a_bed(tmp_path, sign, positive, attr):
    """Depths positive down come out whichever way the file counts; land is negative and a
    missing value stays missing.

    Mutants: the attribute not read, or read with its case -> red (refused).
    """
    lon, lat = centres(-60, -40, 1), centres(-70, -60, 1)
    depth = np.full((lat.size, lon.size), 250.0)
    depth[2, 3], depth[4, 5] = -30.0, np.nan
    path = write(tmp_path / "bed.nc", lon, lat, sign * depth, positive=attr)
    found = load_bed(_spec(path, positive=positive), Box(-60.0, 20.0, -70.0, -60.0))
    np.testing.assert_array_equal(found.data, depth.astype(np.float32))


def test_a_bed_refused(tmp_path):
    """The direction and the units are never guessed."""
    lon, lat = centres(-60, -40, 1), centres(-70, -60, 1)
    path = write(tmp_path / "bed.nc", lon, lat, _relief)
    with pytest.raises(ValueError, match="data.maps.bed: z does not say whether its values are "
                                         "heights or depths; set positive: up"):
        load_bed(_spec(path), BOX)
    path = write(tmp_path / "km.nc", lon, lat, _relief, units="km")
    with pytest.raises(ValueError, match="data.maps.bed: z is in 'km'; a bed is in metres"):
        load_bed(_spec(path, positive="up"), BOX)
    path = write(tmp_path / "none.nc", lon, lat, _relief, units=None)
    with pytest.raises(ValueError, match="data.maps.bed: z has no units attribute; a bed is in "
                                         "metres: set units: m when it is"):
        load_bed(_spec(path, positive="up"), BOX)
    assert load_bed(_spec(path, positive="up", units="m"), BOX).data.size


def test_the_configuration_wins(tmp_path):
    """Against an attribute the configuration wins, with a warning."""
    lon, lat = centres(-60, -40, 1), centres(-70, -60, 1)
    path = write(tmp_path / "bed.nc", lon, lat, np.full((10, 20), 5.0), units="1",
                 positive="up")
    with pytest.warns(UserWarning) as said:
        found = load_bed(_spec(path, positive="down", units="m"), BOX)
    assert [str(w.message) for w in said] == [
        "data.maps.bed: units 'm' wins over the units attribute '1' of z",
        "data.maps.bed: positive 'down' wins over the attribute positive 'up' of z"]
    assert (found.data == 5.0).all()


@pytest.mark.parametrize("text", ["m", "metre", "meters"])
def test_the_same_units_written_differently(tmp_path, recwarn, text):
    """``units: m`` over a file in ``meters`` is no contradiction.

    Mutant: the spellings compared -> red (a warning)."""
    lon, lat = centres(-60, -40, 1), centres(-70, -60, 1)
    path = write(tmp_path / "bed.nc", lon, lat, np.full((10, 20), 5.0), units=text)
    load_bed(_spec(path, positive="down", units="m"), BOX)
    assert not [w for w in recwarn if "wins over" in str(w.message)]
