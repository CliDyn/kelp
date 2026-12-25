"""The mesh of currents at cell centres (``mesh.type: lonlat_centre``): cells around the
points, land from the first record, the floor from the static file."""
import warnings

import numpy as np
import pytest
import xarray as xr

from kelp.cli.main import main as kelp
from kelp.core.config import load_config
from kelp.core.rotation import euler_matrix, rotate_lonlat
from kelp.core.side_grid import E, N, S, W
from kelp.readers import get_reader, load_run_mesh
from tests._centre_files import fields, layers, save, static
from tests.test_mitgcm_reader import _yaml

M = 111120.0
Z = np.array([5.0, 15.0, 30.0, 50.0])                   # interfaces 0, 10, 22.5, 40, 60
STAMPS = {"time_averaging": "unset", "time_stamp": "start", "time_window": "1 d"}


def _run(folder, *, three_d=True, mesh=None, data=None, **more):
    """The configuration of a run on ``cur.nc`` and, in 3-D, ``static.nc``."""
    return _yaml(folder, three_d=three_d, mesh={"type": "lonlat_centre", "meshpath": "static.nc" if three_d
                                                else "unset", **(mesh or {})},
                 data={"ncinput": "cur.nc", **STAMPS, **(data or {})},
                 time={"start_time_idx": "unset", "start_date": "2020-01-01T12:00"}, **more)


def _mesh(path):
    config = load_config(str(path))
    return load_run_mesh(get_reader(config.mesh.type), config)


def _write(folder, lon, lat, levels, depth=None, z=Z, **more):
    """Currents with numbers in the first ``levels`` layers of every cell, and their static file."""
    a = layers(levels, len(z))[None]
    save(folder / "cur.nc", fields(lon, lat, z, uo=a, vo=a, **more))
    if depth is not None:
        save(folder / "static.nc", static(lon, lat, depth))


def _cells(mesh, lon, lat):
    """The element around every point ``(lat, lon)`` of the files, -1 on land."""
    n, out = mesh.sides.n_wet, np.full((len(lat), len(lon)), -1)
    for e, (x, y) in enumerate(zip(mesh.elem_center_lon[:n], mesh.elem_center_lat[:n])):
        off = np.abs((np.asarray(lon) - x + 180.0) % 360.0 - 180.0)
        out[np.argmin(np.abs(np.asarray(lat) - y)), np.argmin(off)] = e
    return out


def _arrays(mesh):
    s, v = mesh.sides, mesh.sides.vertical
    return [mesh.nodes_lon, mesh.nodes_lat, mesh.elem_nodes, mesh.depth, s.cell_sides, s.side_width,
            s.cell_area, s.cell_levels, s.closed_sides, v.zw, v.cell_bottom_e3, v.side_kb, v.side_e3]


def _refused(path, capsys, *texts):
    """``kelp info`` refuses with the texts."""
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr().err
    for text in texts:
        assert text in said


# ---------------------------------------------------------------------------
# cells, sides, floor
# ---------------------------------------------------------------------------

LON, LAT = 10.0 + 0.1 * np.arange(4), 0.1 * np.arange(3)
#: levels with numbers, and the depth of the floor
LEVELS = np.array([[4, 3, 0, 4], [2, 4, 4, 1], [4, 4, 2, 4]])
DEPTH = np.array([[45.0, 52.0, 70.0, 50.0], [14.0, 30.0, 42.0, 6.0], [60.0, 10.05, 20.0, 41.0]])


def test_cells_by_hand(tmp_path):
    """Floors inside a layer, one below the last level with numbers (0, 1), one with numbers
    under it (1, 1), one that leaves too little water in the next layer (2, 1)."""
    _write(tmp_path, LON, LAT, LEVELS, DEPTH)
    mesh = _mesh(_run(tmp_path))
    s, v, cell = mesh.sides, mesh.sides.vertical, _cells(mesh, LON, LAT)
    np.testing.assert_allclose(v.zw, [0.0, 10.0, 22.5, 40.0, 60.0])
    assert s.n_wet == 11 and cell[0, 2] == -1 and v.cell_metres == "shrunk"
    np.testing.assert_array_equal(np.where(cell < 0, 0, s.cell_levels[cell]),
                                  [[4, 3, 0, 4], [2, 3, 4, 1], [4, 1, 2, 4]])
    np.testing.assert_allclose(np.where(cell < 0, 0.0, v.cell_bottom_e3[cell]),
                               [[5.0, 29.5, 0.0, 10.0], [4.0, 7.5, 2.0, 6.0], [20.0, 10.05, 10.0, 1.0]],
                               atol=1e-5)
    levels = mesh.reader_data.side_levels
    for (j, i), place, n, thick in [
            ((0, 0), E, 3, 17.5), ((1, 0), E, 2, 4.0), ((1, 1), E, 3, 7.5), ((1, 2), E, 1, 6.0),
            ((0, 0), N, 2, 4.0), ((0, 1), N, 3, 7.5), ((1, 3), N, 1, 6.0), ((2, 0), E, 1, 10.0),
            ((0, 1), E, 0, 0.0), ((0, 3), W, 0, 0.0), ((1, 2), S, 0, 0.0),        # against land
            ((0, 0), W, 4, 5.0), ((2, 0), W, 4, 20.0), ((2, 1), N, 1, 10.05), ((0, 3), E, 4, 10.0),
            ((1, 3), E, 1, 6.0), ((0, 1), S, 3, 29.5)]:                          # the rim: its own cell
        side = s.cell_sides[cell[j, i], place]
        assert levels[side] == n and v.side_kb[side] == n - 1, (j, i, place)
        assert v.side_e3[side] == pytest.approx(thick, abs=1e-5), (j, i, place)
        assert s.closed_sides[side] == (n == 0), (j, i, place)
    # one side between two cells, and the metres of the step
    assert s.cell_sides[cell[0, 0], E] == s.cell_sides[cell[0, 1], W]
    assert s.cell_sides[cell[1, 0], N] == s.cell_sides[cell[2, 0], S]
    e = cell[1, 1]
    corners = mesh.elem_nodes[e]
    np.testing.assert_allclose(mesh.nodes_lon[corners], [10.05, 10.15, 10.15, 10.05])
    np.testing.assert_allclose(mesh.nodes_lat[corners], [0.05, 0.05, 0.15, 0.15])
    np.testing.assert_allclose(s.side_width[s.cell_sides[e]],
                               0.1 * M * np.array([1, 1, *np.cos(np.deg2rad([0.05, 0.15]))]))
    np.testing.assert_allclose(s.cell_area[e], (0.1 * M) ** 2 * np.cos(np.deg2rad(0.1)), rtol=1e-6)
    assert mesh.reader_data.layout == (
        "3 x 4 cells (rows x columns), 4 levels, all four edges open where wet, layers at rest; floor from "
        "static.nc (deptho): 11 wet cells, 0 made land (less than 0.1 m of water), 0 cut at the last level, "
        "1 without a number at a level above the floor (the last number holds down to it); "
        "speeds averaged from the centres to the sides")


def test_values_below_the_floor_are_cut(tmp_path):
    """Currents without a gap down to the last level, in 12 m of water."""
    _write(tmp_path, LON, LAT, np.full((3, 4), 4), np.full((3, 4), 12.0))
    s = _mesh(_run(tmp_path)).sides
    assert (s.cell_levels[:12] == 2).all()
    np.testing.assert_allclose(s.vertical.cell_bottom_e3[:12], 2.0)


@pytest.mark.parametrize("three_d", [True, False], ids=["3d", "2d"])
def test_a_flat_with_no_water_is_land(tmp_path, three_d):
    depth = np.full((3, 4), 12.0)
    depth[1, 1:3] = 0.05, 0.15
    _write(tmp_path, LON, LAT, np.full((3, 4), 4), depth)
    mesh = _mesh(_run(tmp_path, three_d=three_d, mesh={"meshpath": "static.nc"}))
    cell = _cells(mesh, LON, LAT)
    assert cell[1, 1] == -1 and cell[1, 2] >= 0 and mesh.sides.n_wet == 11
    assert mesh.sides.closed_sides[mesh.sides.cell_sides[cell[1, 2], W]]
    assert "11 wet cells, 1 made land (less than 0.1 m of water)" in mesh.reader_data.layout


def test_a_run_in_2d_needs_no_static_file(tmp_path):
    _write(tmp_path, LON, LAT, LEVELS)
    mesh = _mesh(_run(tmp_path, three_d=False))
    assert mesh.sides.vertical is None and mesh.sides.n_wet == 11
    assert mesh.reader_data.layout.startswith("3 x 4 cells (rows x columns), the top level, all four "
                                              "edges open where wet, layers at rest; 11 wet cells; ")


def test_a_level_above_the_floor_without_a_number_is_told(tmp_path):
    """Numbers down to 15 m.  With the floor at 28 m the level at 30 m has none, as it should; with
    the floor at 35 m one is missing.  Both layers reach the floor.  Mutant: not counted."""
    levels, depth = np.full((3, 4), 4), np.full((3, 4), 55.0)
    levels[0, :2], depth[0, :2] = 2, (28.0, 35.0)
    _write(tmp_path, LON, LAT, levels, depth)
    mesh = _mesh(_run(tmp_path))
    np.testing.assert_allclose(mesh.sides.vertical.cell_bottom_e3[:2], [18.0, 25.0])
    assert ("0 cut at the last level, 1 without a number at a level above the floor (the last "
            "number holds down to it)") in mesh.reader_data.layout


def test_a_cut_in_depth(tmp_path):
    """The files end at 60 m in 300 m of water: the last layer stays one layer."""
    depth = np.full((3, 4), 300.0)
    depth[0] = 41.0
    _write(tmp_path, LON, LAT, np.full((3, 4), 4), depth)
    with pytest.warns(RuntimeWarning, match=r"end above the floor in 8 cells.* the last level, 60 m"):
        mesh = _mesh(_run(tmp_path))
    cell = _cells(mesh, LON, LAT)
    np.testing.assert_allclose(mesh.sides.vertical.cell_bottom_e3[cell], [[1.0] * 4, [20.0] * 4, [20.0] * 4])
    assert "8 cut at the last level" in mesh.reader_data.layout


def test_land_is_that_of_the_first_record(tmp_path):
    """The files in any order: the one of the earliest time says it."""
    for name, first, n in (("b.nc", "2020-01-01", 1), ("a.nc", "2020-01-02", 4)):
        levels = np.full((3, 4), 4)
        levels[0, 0] = n - 1
        a = layers(levels, 4)[None]
        save(tmp_path / name, fields(LON, LAT, Z, first=first, uo=a, vo=a))
    assert _mesh(_run(tmp_path, three_d=False, data={"ncinput": ["a.nc", "b.nc"]})).sides.n_wet == 11


# ---------------------------------------------------------------------------
# axes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("turn", ["latitude down", "longitude 0..360"])
def test_axes(tmp_path, turn):
    lon, lat = -2.0 + 0.25 * np.arange(4), 40.0 + 0.25 * np.arange(3)
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
    _write(tmp_path / "one", lon, lat, LEVELS, DEPTH)
    one = _mesh(_run(tmp_path / "one"))
    if turn == "latitude down":
        _write(tmp_path / "two", lon, lat[::-1], LEVELS[::-1], DEPTH[::-1])
    else:
        _write(tmp_path / "two", lon + 360.0, lat, LEVELS, DEPTH)
    two = _mesh(_run(tmp_path / "two"))
    for a, b in zip(_arrays(one), _arrays(two)):
        np.testing.assert_array_equal(a, b)
    # the values are taken from the same points
    n, (j, i) = two.sides.n_wet, divmod(two.reader_data.cells, 4)
    np.testing.assert_array_equal(two.reader_data.lat[j][:n], two.elem_center_lat[:n])
    np.testing.assert_array_equal(two.reader_data.lon[i][:n] % 360.0, two.elem_center_lon[:n] % 360.0)


@pytest.mark.parametrize("lon", [np.arange(-180.0, 180.0, 10.0), np.arange(0.0, 361.0, 10.0)],
                         ids=["open", "repeated"])
def test_a_globe_closes(tmp_path, lon):
    """36 columns, every west side shared with the column before, the seam too."""
    lat = np.arange(-50.0, 60.0, 10.0)
    _write(tmp_path, lon, lat, np.full((lat.size, lon.size), 4), np.full((lat.size, lon.size), 50.0))
    mesh = _mesh(_run(tmp_path))
    s, n_u = mesh.sides, mesh.reader_data.n_u
    assert s.n_wet == 36 * 11 and n_u == 36 * 11
    assert (s.side_cells[:n_u, 1] >= 0).all()
    assert "periodic in x" in mesh.reader_data.layout


def test_the_row_at_the_pole_is_left_out(tmp_path):
    lon, lat = np.arange(0.0, 360.0, 10.0), np.arange(-60.0, 91.0, 10.0)
    _write(tmp_path, lon, lat, np.full((lat.size, 36), 4), np.full((lat.size, 36), 50.0))
    mesh = _mesh(_run(tmp_path))
    assert mesh.sides.n_wet == 36 * 15 and mesh.nodes_lat.max() == 85.0
    assert "1 row left out, whose cells reach a pole" in mesh.reader_data.layout
    assert not mesh.sides.closed_sides.any()                        # the hole is open


def test_a_rotated_frame(tmp_path):
    """The points turn, lengths and areas stay."""
    _write(tmp_path, LON, 80.0 + LAT, LEVELS, DEPTH)
    plain, turned = _mesh(_run(tmp_path)), _mesh(_run(tmp_path, mesh={"rotation": "fesom2"}))
    lon, lat = rotate_lonlat(plain.nodes_lon, plain.nodes_lat, euler_matrix(*turned.rotation_angles))
    np.testing.assert_allclose(turned.nodes_lat, lat, atol=1e-10)
    np.testing.assert_allclose((turned.nodes_lon - lon + 180.0) % 360.0, 180.0, atol=1e-9)
    np.testing.assert_array_equal(turned.sides.side_width, plain.sides.side_width)


# ---------------------------------------------------------------------------
# the static file
# ---------------------------------------------------------------------------

def test_a_larger_static_file(tmp_path):
    """That of the whole product, in the other direction and convention."""
    _write(tmp_path, LON, LAT, LEVELS, DEPTH)
    one = _mesh(_run(tmp_path))
    whole = np.full((7, 9), 999.0)
    whole[2:5, 3:7] = DEPTH
    lon, lat = 10.0 + 0.1 * np.arange(-3, 6), 0.1 * np.arange(-2, 5)
    save(tmp_path / "whole.nc", static(lon.astype(np.float32) + 360.0, lat[::-1], whole[::-1]))
    two = _mesh(_run(tmp_path, mesh={"meshpath": "whole.nc"}))
    for a, b in zip(_arrays(one), _arrays(two)):
        np.testing.assert_array_equal(a, b)


def test_a_static_file_of_other_points_is_refused(tmp_path, capsys):
    _write(tmp_path, LON, LAT, LEVELS, DEPTH)
    save(tmp_path / "static.nc", static(LON + 0.03, LAT, DEPTH))
    _refused(_run(tmp_path), capsys, "the static file does not hold the points of the currents: longitude "
                                     "10 is 0.3 steps from the nearest one")


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def _more(folder, labels, **variables):
    """Currents with other names and labels."""
    a = layers(LEVELS, 4)[None]
    save(folder / "cur.nc", fields(LON, LAT, Z, labels=labels, **{n: a for n in variables or labels}))


def test_no_or_two_candidates_are_refused(tmp_path, capsys):
    east, north = "eastward_sea_water_velocity", "northward_sea_water_velocity"
    path = _run(tmp_path, three_d=False)
    _more(tmp_path, {"speed": "sea_water_speed", "vo": north})
    _refused(path, capsys, "no eastward velocity in the files, which hold speed, vo; set mode.var_u")
    _more(tmp_path, {"uo": east, "uo_detided": east, "vo": north})
    _refused(path, capsys, "uo and uo_detided are both eastward velocities; set mode.var_u")
    config = load_config(str(path))
    config.mode.var_u = "uo_detided"
    assert load_run_mesh(get_reader("lonlat_centre"), config).sides.n_wet == 11


def test_a_label_against_the_name_is_refused(tmp_path, capsys):
    _more(tmp_path, {"uo_detided": "northward_sea_water_velocity", "vo_detided": "eastward_sea_water_velocity"})
    _refused(_run(tmp_path, three_d=False), capsys, " is labelled ", "set mode.var_u and mode.var_v to say "
             "which is which")


def test_a_projected_grid_is_refused(tmp_path, capsys):
    a = layers(LEVELS, 4)[None]
    ds = fields(LON, LAT, Z, uo=a, vo=a)
    lon, lat = np.meshgrid(LON, LAT)
    ds = ds.rename(latitude="y", longitude="x").drop_vars(["x", "y"]).assign(
        longitude=(("y", "x"), lon, {"standard_name": "longitude"}),
        latitude=(("y", "x"), lat, {"standard_name": "latitude"}))
    save(tmp_path / "cur.nc", ds)
    _refused(_run(tmp_path, three_d=False), capsys, "lon and lat must be axes (1-D)",
             "a rotated or projected grid is not supported; uo has the dimensions ('time', 'depth', 'y', 'x')")


def test_3d_without_a_static_file_is_refused(tmp_path, capsys):
    _write(tmp_path, LON, LAT, LEVELS)
    _refused(_run(tmp_path, mesh={"meshpath": "unset"}), capsys,
             "mode.Fdrift3D needs the depth of the sea floor: set mesh.meshpath to the static file of the "
             "product (deptho)")


def test_a_static_file_without_the_depth_is_refused(tmp_path, capsys):
    _write(tmp_path, LON, LAT, LEVELS)
    save(tmp_path / "static.nc", static(LON, LAT, DEPTH).drop_attrs().rename(deptho="mask"))
    _refused(_run(tmp_path), capsys, "no depth of the sea floor (deptho) in ", "which holds mask")


@pytest.mark.parametrize("given", [{}, {"time_averaging": "mean"}], ids=["none", "averaging"])
def test_the_meaning_of_the_stamps_is_required(tmp_path, capsys, given):
    _write(tmp_path, LON, LAT, LEVELS)
    unset = {"time_stamp": "unset", "time_window": "unset"}
    _refused(_run(tmp_path, three_d=False, data={**unset, **given}), capsys,
             "data.time_stamp and data.time_window are required: a cut-out stamps a daily mean at 00:00, "
             "the original file at 12:00")


def test_levels_that_are_no_depths_are_refused(tmp_path, capsys):
    """One level in 3-D; an axis of heights."""
    a = layers(LEVELS, 1)[None]
    save(tmp_path / "cur.nc", fields(LON, LAT, Z[:1], uo=a, vo=a))
    save(tmp_path / "static.nc", static(LON, LAT, DEPTH))
    _refused(_run(tmp_path), capsys, "a 3-D run needs at least two levels, uo has 1")
    a = layers(LEVELS, 4)[None, ::-1]
    save(tmp_path / "cur.nc", fields(LON, LAT, -Z[::-1], uo=a, vo=a))
    _refused(_run(tmp_path, three_d=False), capsys, "must be the depth in metres, positive down")


@pytest.mark.parametrize("section,key,value", [("mode", "sigma_mean", True), ("mesh", "crop_bbox", [0, 1, 0, 1])])
def test_keys_without_effect_are_refused(tmp_path, capsys, section, key, value):
    _write(tmp_path, LON, LAT, LEVELS)
    _refused(_run(tmp_path, three_d=False, **{} if section == "mesh" else {section: {key: value}},
                  mesh={key: value} if section == "mesh" else {}), capsys, f"{section}.{key}" if
             section == "mesh" else key)


def test_info_prints_how_the_grid_was_read(tmp_path, capsys):
    """Without an unexpected warning; the reader's package alone brings no xarray."""
    _write(tmp_path, LON, LAT, LEVELS, DEPTH)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        mesh = _mesh(_run(tmp_path))
    kelp(["info", str(_run(tmp_path))])
    assert f"mesh layout: {mesh.reader_data.layout}" in capsys.readouterr().out
