"""The MITgcm reader on several tiles that are turned against each other.

One ocean is written as one raster and cut into tiles (``tests/_mitgcm_files.py:in_tiles``), in the
layout of ECCO v4 and in the two of xmitgcm.  The cut knows which way each tile lies; the reader has
to find that out.  So the raster run is the answer for the tiles.  Where no raster can go, around a
corner of three cells, the answer is a circle.
"""
import numpy as np
import pytest
import xarray as xr

from kelp.core.config import ModeConfig
from kelp.readers._tiles import corners_from_sw, join_corners, on_sphere, sides_across, without_corner
from kelp.readers.mitgcm._grid import build_mesh, load_grid
from kelp.readers.mitgcm.reader import MitgcmReader
from tests._mitgcm_files import (HALF, PLAIN, M, around, box, four_quarters, in_tiles, make, save,
                                 three_rhombi, uniform)
from tests.test_mitgcm_reader import (ALIVE, AMP, DT, H, N_RUN, OMEGA, OUTSIDE, SEEDS, STEPS, _polar,
                                      _refused, _to_pole, _track, _uneven_flow, _yaml)
from tests.test_side_ice_files import _open

LAYOUTS = ("ecco", "llc", "cs")
#: the four quarters meet at 5 E 0 N; one row and column of the raster lie outside of them
MID, HALF_WIDTH = 13, 12
TILES = four_quarters(HALF_WIDTH, MID)


@pytest.fixture(scope="module")
def basin():
    """Rows of uneven width, three or four levels, islands, one of them at a turned joint."""
    b = box(3.7, H, 2 * MID, -1.3, 1.3, 2 * MID, islands=((2, 2), (13, 18), (20, 7), (24, 24)))
    b.edges[MID] = 0.0
    return b


@pytest.fixture(scope="module")
def ocean(basin):
    return make("xmitgcm", _uneven_flow, basin, amp=AMP, dt_file=3 * 3600)


@pytest.fixture(scope="module")
def raster_run(tmp_path_factory, ocean):
    d = tmp_path_factory.mktemp("raster")
    save(d, *ocean)
    return _run(d)


def _run(folder, three_d=True, **more):
    more = {"numerics": {"sample_interp": "nearest"}, "mode": {
        "Fdrift2D": not three_d, "Fdrift3D": three_d, "sample_vars": ["SALT", "ETAN"]}, **more}
    return _track(_yaml(folder, SEEDS, n_steps=N_RUN, three_d=three_d, **more))[0]


def _write(folder, ocean, corners, layout, tiles=TILES, size=HALF_WIDTH // 2, change=None, **more):
    grid, data = in_tiles(*ocean, corners, tiles, size, layout, **more)
    if change is not None:
        grid, data = change(grid, data)
    save(folder, grid, data)
    return folder


def _mesh(folder):
    return build_mesh(load_grid(folder / "grid.nc"), "test")


# ---------------------------------------------------------------------------
# one ocean, two ways to store it
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layout", LAYOUTS)
def test_tiles_give_the_tracks_of_the_raster(tmp_path, basin, ocean, raster_run, layout):
    """Another speed on every side, partial cells, W: the same way, depth and samples over straight
    and turned joints; one more tile is blank, with corners of 0 or without a number.
    Mutants: the sign turned at turned joints; u for v there; the sides of joints closed; corners
    equal only without any distance (ecco); the tiles of ``cs`` taken for rows."""
    _write(tmp_path, ocean, basin.corners, layout, blank=np.nan if layout == "ecco" else 0.0)
    out = _run(tmp_path)
    alive = raster_run["status"] == ALIVE           # a few steps cut a corner of the coast
    assert alive[:, 0].all() and alive[:, -1].mean() > 0.9
    near = dict(rtol=0, atol=3e-6 if layout == "ecco" else 1e-10)
    np.testing.assert_array_equal(out["status"], raster_run["status"])
    for name in ("lon", "lat"):
        np.testing.assert_allclose(out[name], raster_run[name], **near)
    np.testing.assert_allclose(out["z"], raster_run["z"], rtol=0, atol=1000 * near["atol"])
    np.testing.assert_allclose(out["vel_w"], raster_run["vel_w"], rtol=1e-4, atol=1e-8)
    for name in ("SALT", "ETAN"):
        np.testing.assert_array_equal(out[name], raster_run[name])
    mesh = _mesh(tmp_path)
    # 2 * 23 cells at the rim have no place for a side, 4 beside them a corner that no tile stores
    left_out = 46 if layout == "ecco" else 50
    assert mesh.sides.n_wet == (basin.levels[1:25, 1:25] > 0).sum() - left_out
    layout_line = mesh.reader_data.layout
    assert "17 tiles of 6 x 6 cells" in layout_line and "1 of them blank" in layout_line
    assert "24 joints with water, 8 of them turned" in layout_line


def test_a_2d_run_reads_the_top_level_of_all_tiles(tmp_path, basin, ocean):
    save(tmp_path / "raster", *ocean)
    want = _run(tmp_path / "raster", three_d=False)
    for layout in ("llc", "cs"):
        out = _run(_write(tmp_path / layout, ocean, basin.corners, layout), three_d=False)
        for name in ("lon", "lat", "SALT"):
            np.testing.assert_allclose(out[name], want[name], rtol=0, atol=1e-10)


@pytest.mark.parametrize("files", [1, 2])
def test_tiles_between_rows_and_columns_are_read_by_records(tmp_path, basin, ocean, files):
    """``cs``: one record, in a 2-D run one level of it, with the tiles before the rows."""
    _, data = in_tiles(*ocean, basin.corners, TILES, 6, "cs")
    names = [str(tmp_path / f"{n}.nc") for n in range(files)]
    for n, name in enumerate(names):
        data.isel(time=slice(0, 5) if files == 1 else slice(3 * n, 3 * n + 3)).to_netcdf(name)
    for three_d in (False, True):
        with MitgcmReader.open_dataset(names, mode_cfg=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d)) as ds:
            assert ds.u.dims == ("time", "z", "tile", "y", "xg") and ds.v.dims[2:] == ("tile", "yg", "x")
            assert ds.u.chunks == ((1,) * 5, (4,) if three_d else (1,) * 4, (16,), (6,), (6,))
            np.testing.assert_array_equal(ds.u[2].values, np.moveaxis(data.UVEL.values[2], 2, 1))


def test_over_the_pole_on_tiles(tmp_path, basin, capsys):
    """The pole is the corner where the four quarters meet, as in the cap of an llc grid."""
    ocean = make("xmitgcm", uniform(0.5, 0.12), basin, dt_file=60 * 3600)
    corners = _to_pole(*basin.corners)
    seeds = np.array([[4.4, -0.14, 0.0], [4.5, 0.31, 0.0], [4.3, -0.45, 0.0]])
    turned = np.column_stack([*_to_pole(seeds[:, 0], seeds[:, 1]), seeds[:, 2]])
    save(tmp_path / "flat", *ocean)
    _, lon, lat = _track(_yaml(tmp_path / "flat", seeds, n_steps=60))
    want = on_sphere(*_to_pole(lon, lat))
    for layout in ("ecco", "llc"):
        d = _write(tmp_path / layout, ocean, corners, layout)
        _refused(_yaml(d, turned), capsys, "4 wet cells lie at a pole", "(tile, j, i) = "
                 if layout == "ecco" else "(face, j, i) = ", "set mesh.rotation: fesom2")
        out, x, y = _track(_yaml(d, turned, n_steps=60, mesh={"rotation": "fesom2"}))
        assert (out["status"] == ALIVE).all() and y.max() > 89.97
        assert np.linalg.norm(on_sphere(x, y) - want, axis=-1).max() < 2e-3 * M     # 1 / 50 of a cell


@pytest.mark.parametrize("layout", ["llc", "cs"])
def test_sea_ice_on_tiles(tmp_path, layout):
    """The ice of a stream on the run's own tiles: the speeds of a normal read of the top layer.
    Without land only the numbers of the tiles tell that they are in another order.
    Mutant: the tiles of ``cs`` not brought before the rows."""
    flat = box(3.7, H, 2 * MID, -1.3, 1.3, 2 * MID, lowest=4)
    d = _write(tmp_path, make("xmitgcm", _uneven_flow, flat, amp=AMP), flat.corners, layout)
    mesh, names = _mesh(d), {"UVEL": "SIuice", "VVEL": "SIvice", "THETA": "SIarea"}
    with xr.open_dataset(d / "data.nc", decode_times=False) as ds:
        ice = ds[list(names)].isel(k=0).rename(names).load()
    ice.to_netcdf(d / "ice.nc")
    roles = {"u": "SIuice", "v": "SIvice", "conc": "SIarea"}
    stream = _open(d / "ice.nc", mesh, roles, "mitgcm")
    mode = ModeConfig(Fdrift2D=True, Fdrift3D=False, sample_vars=["THETA"])
    with MitgcmReader.open_dataset(str(d / "data.nc"), mode_cfg=mode) as ds:
        want = MitgcmReader.read_velocities(ds, 2, mesh, mode, sample_vars=["THETA"])
    got = stream.read(2)
    np.testing.assert_array_equal(got["u"], want.u)
    np.testing.assert_array_equal(got["conc"], want.scalars["THETA"])
    ice.isel(face=slice(None, None, -1)).to_netcdf(d / "other.nc")
    with pytest.raises(ValueError, match="data.aux_streams.ice: SI.* has the tiles .15 14"):
        _open(d / "other.nc", mesh, roles, "mitgcm")


# ---------------------------------------------------------------------------
# a corner of three cells
# ---------------------------------------------------------------------------

def _circle(x, y):
    return 0.5 * OMEGA * M * M * np.minimum((x - 5.0) ** 2 + y ** 2, 0.8 ** 2)


@pytest.mark.parametrize("stored", [True, False], ids=["stored", "in no tile"])
def test_a_circle_around_a_corner_of_three_cells_closes(tmp_path, stored):
    """One turn over three joints ends on the way it began.  The corner is found without ``XC_bnds``
    where a tile stores it.  Mutant: without ``maskInC`` the first row of every tile left out."""
    save(tmp_path, *three_rhombi(around(_circle), stored, bounds=not stored, dt_file=2 * STEPS * DT))
    r0, angle = np.array([0.03, 0.2, 0.35, 0.5, 0.62]), np.deg2rad([10.0, 100.0, 170.0, 250.0, 330.0])
    seeds = np.column_stack([5.0 + r0 * np.cos(angle), r0 * np.sin(angle), np.zeros(5)])
    out, lon, lat = _track(_yaml(tmp_path, seeds, dt=DT, n_steps=STEPS * 6 // 5))
    r, turned = _polar(lon, lat)
    assert (out["status"] == ALIVE).all() and np.abs(r - r0[:, None]).max() < 0.02
    # one speed per side: faster than the flow in the cells at the corner, which are as large as the way
    np.testing.assert_allclose(turned[2:, STEPS], 2.0 * np.pi, rtol=0.05)
    np.testing.assert_allclose([np.interp(2.0 * np.pi, a, b) for a, b in zip(turned, r)], r0,
                               atol=2e-3)       # 1.1e-3 with this step, 3.6e-4 with a quarter of it
    mesh = _mesh(tmp_path)
    at = np.flatnonzero(np.hypot(mesh.nodes_lon - 5.0, mesh.nodes_lat) < 1e-9)
    assert at.size == 1 and (mesh.elem_nodes == at[0]).sum() == 3
    assert ("3 joints with water, 1 of them turned" if stored else "3 joints with water, 3 of them turned"
            ) in mesh.reader_data.layout


def test_a_wet_cell_with_a_corner_in_no_file_is_refused(tmp_path, capsys):
    """Beside dry cells the same corner matters to nobody."""
    grid, data = three_rhombi(uniform(0.1, 0.0), False)
    save(tmp_path, grid, data)
    _refused(_yaml(tmp_path), capsys, "3 wet cells have a corner that is the south-west corner of no cell",
             "(face, j, i) = (0, 0, 9)", "XC_bnds and YC_bnds")
    for f in range(3):
        for name in ("hFacC", "hFacW", "hFacS"):
            grid[name].values[:, f, 0, 9] = 0.0
        grid.hFacW.values[:, f, 0, 9] = grid.hFacS.values[:, f, 1, 9] = grid.hFacS.values[:, f, 0, 9] = 0.0
    save(tmp_path / "dry", grid, data)
    # rows and columns 1 .. 8 of each tile, those at the joints, without the three dry cells
    assert _mesh(tmp_path / "dry").sides.n_wet == 3 * (9 * 9 - 1)


# ---------------------------------------------------------------------------
# the rim of the set
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mask", [False, True], ids=["no mask", "maskInC"])
def test_a_cut_of_the_tiles_has_open_edges(tmp_path, basin, mask):
    """Two of the four quarters, corners from ``XG, YG`` alone.  A particle leaves where the next tile is
    missing, there is no coast.  Without ``maskInC`` the cells without a neighbour in the west or south
    are left out as well, at the rim only."""
    flat = box(3.7, H, 2 * MID, -1.3, 1.3, 2 * MID, lowest=4)
    grid, data = make("xmitgcm", uniform(0.5, 0.0), flat, dt_file=20 * 3600, inside=True if mask else None)
    tiles = TILES[:4] + TILES[12:]                      # the southern half: 24 x 12 cells
    _write(tmp_path, (grid, data), flat.corners, "llc", tiles=tiles)
    mesh = _mesh(tmp_path)
    cells = mesh.reader_data.cells
    # PLAIN in the west: its first row and column are the rim in the south and west, its north has no
    # place.  BACK in the east: its last row is the east, its last column the south, both without a
    # place; its first column is the rim in the north.  With the mask one cell more is out: the last
    # one of the first row of PLAIN, whose south-east corner is stored nowhere
    assert mesh.sides.n_wet == ((12 * 11 - 1 + 11 * 11) if mask else (11 * 10 + 11 * 10))
    assert mesh.n_elements == mesh.sides.n_wet and mesh.sides.closed_sides.sum() == 0
    j, i = cells // 6 % 6, cells % 6
    assert ((cells // 36 == 0) & (j == 0)).any() == mask
    assert ((cells // 36 == 3) & (j == 0)).sum() == 6 and ((cells // 36 == 3) & (i == 0)).sum() == 5
    line = mesh.reader_data.layout
    assert f"{12 + 1 + 23 if mask else 0} wet cells left out, whose east or north side" in line
    assert ("no maskInC" in line) == (not mask)
    out, lon, _ = _track(_yaml(tmp_path, [[5.95, -0.5, 0.0], [4.95, -0.5, 0.0]], n_steps=20))
    step, edge = 0.5 * 3600 / M, 5.0 + 11 * H
    inside = int((edge - 5.95) / step)
    assert (out["status"][0, :inside] == ALIVE).all() and (out["status"][0, inside:] == OUTSIDE).all()
    np.testing.assert_allclose(lon[1], 4.95 + step * np.arange(21), atol=2e-5)      # over a turned joint


def test_one_tile_is_one_raster(tmp_path, basin, ocean):
    """A dimension of size 1: the cells and sides of the raster with the same cut."""
    lon, lat = basin.corners
    n = 2 * MID - 1
    _write(tmp_path / "tile", ocean, (lon, lat), "llc", tiles=[((0, 0), PLAIN)], size=n)
    grid = ocean[0].isel(XC=slice(n), XG=slice(n), YC=slice(n), YG=slice(n))
    save(tmp_path / "raster", grid, ocean[1])
    one, want = _mesh(tmp_path / "tile"), _mesh(tmp_path / "raster")
    np.testing.assert_array_equal(one.reader_data.cells, want.reader_data.cells)
    np.testing.assert_array_equal(one.reader_data.used, want.reader_data.used)
    np.testing.assert_array_equal(one.sides.cell_sides, want.sides.cell_sides)
    np.testing.assert_array_equal(one.sides.side_width, want.sides.side_width)
    np.testing.assert_allclose(one.nodes_lon[one.elem_nodes], want.nodes_lon[want.elem_nodes], atol=1e-12)


def test_tiles_that_close_around_the_earth(tmp_path):
    """Three tiles side by side, the last one borders on the first; longitudes jump by a turn there."""
    b = box(-180.0, 10.0, 36, -60.0, 60.0, 12, lowest=4)
    grid, data = make("xmitgcm", uniform(2.0, 0.0), b, dt_file=400 * 86400)
    _write(tmp_path, (grid, data), b.corners, "llc", tiles=[((12 * t, 0), PLAIN) for t in range(3)], size=12)
    assert "3 joints with water, 0 of them turned" in _mesh(tmp_path).reader_data.layout
    _, lon, lat = _track(_yaml(tmp_path, [175.0, -33.0, 0.0], dt=86400, n_steps=250))
    way = np.unwrap(np.deg2rad(lon[0]))
    np.testing.assert_allclose(np.rad2deg(way[-1] - way[0]),
                               2.0 * 86400 * 250 / (M * np.cos(np.deg2rad(33.0))), rtol=1e-3)
    np.testing.assert_allclose(lat, -33.0, atol=1e-9)


# ---------------------------------------------------------------------------
# refused
# ---------------------------------------------------------------------------

def _pad(names, dim):
    """One more column or row, as in files that hold the sides at a joint twice."""
    def change(g, d):
        g, d = (ds.drop_vars([v for v in ("i_g", "j_g") if v in ds.coords]) for ds in (g, d))
        return g.pad({dim: (0, 1)}, mode="wrap") if "g" in names else g, d.pad(
            {dim: (0, 1)}, mode="wrap") if "d" in names else d
    return change


def _bounds_turned(g, d):
    return g.assign(XC_bnds=g.XC_bnds.isel(nb=[0, 3, 2, 1]), YC_bnds=g.YC_bnds.isel(nb=[0, 3, 2, 1])), d


def _order(names):
    def change(g, d):
        back = d[names].isel(face=slice(None, None, -1))
        return g, xr.merge([d.drop_vars([*names, "face"]), back])
    return change


REFUSED = {
    "sides twice in the grid": ("llc", _pad("g", "i_g"), {}, ["has 16 x 6 x 7 points", "no side twice"]),
    "sides twice in the data": ("llc", _pad("d", "i_g"), {}, ["U has 16 x 6 x 7 points, the grid 16 x 6 x 6"]),
    "bounds in another order": ("ecco", _bounds_turned, {}, ["XC_bnds and YC_bnds must hold the corners",
                                                             "south-west, south-east, north-east, north-west"]),
    "a corner array for one tile": ("llc", lambda g, d: (g.assign(YG=g.YG.isel(face=0, drop=True)), d), {},
                                    ["YG ('j_g', 'i_g') does not have the dimension 'face'"]),
    "data of one tile": ("llc", lambda g, d: (g, d.isel(face=0)), {},
                         ["U has the dimensions", "the grid has 'face', which counts the tiles"]),
    "tiles in another order": ("llc", _order(["UVEL", "VVEL", "THETA", "SALT", "ETAN"]), {},
                               ["U has the tiles [15 14", "in the same order"]),
    "latitudes in metres": ("llc", lambda g, d: (g.assign(YG=g.YG * 1e5), d), {}, ["YG reaches"]),
    "no areas": ("llc", lambda g, d: (g.assign(rA=0 * g.rA), d), {}, ["no cell has an area rA above 0"]),
}


@pytest.mark.parametrize("case", REFUSED)
def test_refused_tiles(tmp_path, basin, ocean, capsys, case):
    layout, change, more, texts = REFUSED[case]
    _write(tmp_path, ocean, basin.corners, layout, change=change)
    _refused(_yaml(tmp_path, SEEDS, **more), capsys, *texts)


def test_scalars_of_other_tiles_are_refused(tmp_path, basin, ocean, capsys):
    """From files of their own: another number of tiles, another order."""
    d = _write(tmp_path, ocean, basin.corners, "llc")
    with xr.open_dataset(d / "data.nc", decode_times=False) as ds:
        theta = ds[["THETA"]].load()
        ds.drop_vars("THETA").load().to_netcdf(d / "flow.nc")
    for change, text in ((slice(4), "has 4 x 6 x 6 points, the cells of UVEL"),
                         (slice(None, None, -1), "THETA has the tiles [15 14")):
        name = f"theta{change.start}{change.stop}.nc"
        theta.isel(face=change).to_netcdf(d / name)
        _refused(_yaml(d, SEEDS, mode={"sample_vars": ["THETA"]}, data={
            "ncinput": "flow.nc", "ncinput_scalars": name}), capsys, text)


@pytest.mark.parametrize("mask", [True, False], ids=["maskInC", "no mask"])
def test_a_joint_of_two_south_sides_is_refused(tmp_path, basin, ocean, capsys, mask):
    """Two tiles with their south sides on each other: both store the side, in opposite directions."""
    _write(tmp_path, ocean, basin.corners, "llc", tiles=[((7, 13), PLAIN), ((13, 13), HALF)],
           change=None if mask else lambda g, d: (g.drop_vars("maskInC"), d))
    _refused(_yaml(tmp_path, SEEDS), capsys, "6 sides are stored by both of their cells",
             "(face, j, i) = (0, 0, 0) and (face, j, i) = (1, 0, 5)")


# ---------------------------------------------------------------------------
# the parts
# ---------------------------------------------------------------------------

def test_corners_of_two_tiles_by_hand():
    """Two tiles of 1 x 2 cells of 1 degree at the date line; the second stands on its side: its south
    is the east of the first.  Cells 0, 1 | 2, 3 from south to north, as its columns run south."""
    deg = np.deg2rad(1.0) * 6.37e6
    lon = np.array([[[178.0, 179.0]], [[-180.0, 180.0 + 2e-6]]])
    lat = np.array([[[0.0, 0.0]], [[1.0, 0.0]]])
    x, y = corners_from_sw(lon, lat, np.full(lon.shape, deg), np.full(lon.shape, deg))
    # a tile one cell high says nothing of its north; the last corner in the south is in no array
    np.testing.assert_array_equal(np.isnan(x), [[0, 0, 1, 1], [0, 0, 1, 1], [0, 0, 1, 1], [0, 1, 1, 1]])
    np.testing.assert_allclose([x[1, 1] % 360.0, y[1, 1]], [180.0, 0.0], atol=1e-5)
    full = [[[178, 0], [179, 0], [179, 1], [178, 1]], [[179, 0], [180, 0], [180, 1], [179, 1]],
            [[-180, 1], [-180, 0], [-179, 0], [-179, 1]]]
    full = np.array(full, float)
    full[2, 1, 0] += 5e-6                               # half a metre
    nx, ny, quads = join_corners(full[..., 0], full[..., 1])
    np.testing.assert_array_equal(quads, [[0, 1, 2, 3], [1, 4, 5, 2], [5, 4, 6, 7]])
    assert nx[4] == 180.0 and ny[5] == 1.0
    assert join_corners(full[..., 0], full[..., 1], tol=1e-3)[0].size == 9
    points, twice = sides_across(quads, np.array([0, 1, 2]), np.array([3, 4, 5]))
    np.testing.assert_array_equal(points, [[0, 1, 3, -1], [1, 5, 4, -1], [2, -1, 5, -1]])
    assert twice.shape == (0, 2)


def test_corners_from_the_south_west_ones_are_those_of_the_bounds(basin, ocean):
    """16 tiles: every corner inside the set, none beyond its rim."""
    grid, _ = in_tiles(*ocean, basin.corners, TILES, 6, "llc", bounds=True)
    x, y = corners_from_sw(*(grid[n].values for n in ("XG", "YG", "dxG", "dyG")))
    have, want = on_sphere(x, y), on_sphere(*(grid[n].values.reshape(-1, 4) for n in ("XC_bnds", "YC_bnds")))
    off = np.linalg.norm(have - want, axis=-1)
    assert np.nanmax(off) < 1e-6
    lost = np.isnan(off).any(axis=1).reshape(16, 6, 6)
    # the east and north rims of QUARTER and BACK, which no tile borders on, and the four cells of
    # PLAIN and HALF beside the ends of these rims
    j, i = np.mgrid[0:6, 0:6]
    assert lost.sum() == 2 * (12 + 11) + 4
    np.testing.assert_array_equal(np.argwhere(lost[[0, 1, 2, 3, 8, 9, 10, 11]]),
                                  [[1, 0, 5], [2, 5, 0], [5, 0, 5], [6, 5, 0]])
    np.testing.assert_array_equal(lost[7], (j == 5) | (i == 5))
    assert not without_corner(join_corners(x, y)[2]).any()
