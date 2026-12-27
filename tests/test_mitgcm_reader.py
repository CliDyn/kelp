"""The MITgcm reader (``mesh.type: mitgcm``) on synthetic files of its three forms.

The files come from ``tests/_mitgcm_files.py``, which knows nothing of the reader: every
speed is the flux of a given flow over the side's own width and open thickness, so the
paths are known (a circle, a parallel of latitude, a straight line, the depth in a flow
that spreads).  The runs go through ``kelp run`` and ``kelp info``.
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import ModeConfig, load_config
from kelp.core.particles import ParticleStatus
from kelp.readers.mitgcm._grid import build_mesh, load_grid
from kelp.readers.mitgcm.reader import MitgcmReader
from kelp.statistics import FlowSampler, open_statistics
from kelp.writers import load_trajectories
from tests import _surface_drift_synth as sd
from tests._interval_warning import interval_warnings
from tests._mitgcm_files import DZ, FORMS, M, ZW, around, box, cell_mark, make, save, uniform, write
from tests.test_side_modules import LAW, _grain_speed

#: a ``time`` section with a date in place of the first record
DATED = {"start_date": "2020-01-01T00:00", "start_time_idx": "unset"}
ALIVE, OUTSIDE = int(ParticleStatus.ALIVE), int(ParticleStatus.OUTSIDE)
DAY = 86400


# ---------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------

def _yaml(folder, seeds=None, *, tag="run", dt=3600, n_steps=1, three_d=False, **more):
    """Seeds and configuration of a run in ``folder``; ``more`` are sections."""
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
           "mesh": {"type": "mitgcm", "meshpath": "grid.nc"},
           "data": {"ncinput": "data.nc", "inicloud": f"{tag}.dat", "time_averaging": "instant",
                    "output_path": f"{tag}.zarr"},
           "time": {"start_time_idx": 0, "n_steps": n_steps}}
    for key, value in more.items():
        raw[key] = {**raw.get(key, {}), **value}
    raw = {s: {k: v for k, v in d.items() if v != "unset"} for s, d in raw.items()}
    np.savetxt(folder / f"{tag}.dat", np.atleast_2d([5.0, 0.0, 1.0] if seeds is None else seeds),
               fmt="%.17g")
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _output(path):
    out = dict(load_trajectories(load_config(str(path)).data.output_path))
    return out, *(np.column_stack([out[f"release_{c}"], out[c]]) for c in ("lon", "lat"))


def _track(path):
    """``kelp run``: the output; longitudes and latitudes with the release first."""
    while (code := kelp(["run", str(path)])) == 75:
        pass
    assert code == 0
    return _output(path)


def _refused(path, capsys, *texts):
    """``kelp info`` and ``kelp run`` refuse, before any output, with the texts."""
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr().err
    with pytest.raises(Exception) as err:
        kelp(["run", str(path)])
        raise SystemExit("the run was not refused")
    for text in texts:
        assert text in said and text in str(err.value)
    assert not path.with_suffix(".zarr").exists()


def _same(a, b):
    assert sorted(a) == sorted(b)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)


def _mesh(folder):
    return build_mesh(load_grid(folder / "grid.nc"), "test")


def _mesh_arrays(mesh):
    s, v = mesh.sides, mesh.sides.vertical
    return {**{n: getattr(mesh, n) for n in ("nodes_lon", "nodes_lat", "depth", "elem_nodes",
                                             "elem_center_lon", "elem_center_lat", "sigma")},
            **{n: getattr(s, n) for n in ("cell_sides", "cell_side_sign", "side_width", "cell_area",
                                          "cell_levels", "n_wet")},
            **{n: getattr(v, n) for n in ("zw", "cell_bottom_e3", "side_kb", "side_e3")}}


# ---------------------------------------------------------------------------
# the grid
# ---------------------------------------------------------------------------

ISLANDS = ((3, 4), (3, 5), (7, 0), (0, 6))


@pytest.fixture(scope="module")
def regional():
    """A box of 10 x 12 cells, 0.1 degrees wide, with islands."""
    return box(4.4, 0.1, 12, -0.5, 0.5, 10, islands=ISLANDS)


@pytest.mark.parametrize("which", ["regional", "global"])
def test_all_forms_give_the_same_mesh(tmp_path, regional, which):
    b = regional if which == "regional" else box(-180.0, 10.0, 36, -60.0, 60.0, 12, islands=ISLANDS)
    meshes = []
    for form in FORMS:
        write(tmp_path / form, form, uniform(0.1, 0.0), b)
        meshes.append(_mesh(tmp_path / form))
    for other in meshes[1:]:
        _same(_mesh_arrays(meshes[0]), _mesh_arrays(other))
        assert other.reader_data.layout == meshes[0].reader_data.layout


def _hand_made():
    """3 columns x 2 rows of 1 degree at the equator, layers of 10 and 20 m; hFac of the row
    j = 0 is (1, 1), (1, .5), (1, 0) by column, so only the columns 0 and 1 of it are cells."""
    hc = np.array([[[1, 1, 1], [1, 1, 1]], [[1, .5, 0], [1, 1, 1]]], float)
    hw = np.array([[[1, 1, 1], [1, 1, 1]], [[0, .5, 0], [1, 1, 1]]], float)
    hs = np.array([[[1, 1, 1], [1, 1, 1]], [[1, .5, 0], [1, .25, 0]]], float)
    deg = np.deg2rad(1.0) * 6.37e6
    return xr.Dataset({
        "hFacC": (("Z", "YC", "XC"), hc), "hFacW": (("Z", "YC", "XG"), hw),
        "hFacS": (("Z", "YG", "XC"), hs), "drF": ("Z", [10.0, 20.0]),
        "dxG": (("YG", "XC"), deg * np.array([[1.001, 1.002, 1.003], [1.004, 1.005, 1.006]])),
        "dyG": (("YC", "XG"), deg * np.array([[0.991, 0.992, 0.993], [0.994, 0.995, 0.996]])),
        "maskInC": (("YC", "XC"), np.ones((2, 3))),
        "rA": (("YC", "XC"), np.array([[11.0, 12, 13], [21, 22, 23]]) * 1e8)},
        coords={"XG": [10.0, 11.0, 12.0], "YG": [0.0, 1.0]})


def test_a_grid_made_by_hand(tmp_path):
    """Sides W, E, S, N of the cells (0, 0) and (0, 1); U points 0 .. 5, V points 6 .. 11."""
    _hand_made().to_netcdf(tmp_path / "grid.nc")
    mesh = _mesh(tmp_path)
    s, deg = mesh.sides, np.deg2rad(1.0) * 6.37e6
    np.testing.assert_array_equal(mesh.reader_data.used, [0, 1, 2, 6, 7, 9, 10])
    np.testing.assert_array_equal(mesh.reader_data.cells, [0, 1])
    np.testing.assert_array_equal(s.cell_sides, [[0, 1, 3, 5], [1, 2, 4, 6]])
    np.testing.assert_array_equal(s.cell_side_sign, np.ones((2, 4)))
    np.testing.assert_allclose(s.side_width / deg, [.991, .992, .993, 1.001, 1.002, 1.004, 1.005],
                               rtol=1e-12)
    np.testing.assert_array_equal(s.cell_area, [11e8, 12e8])
    np.testing.assert_array_equal(s.cell_levels, [2, 2])
    np.testing.assert_array_equal(mesh.sigma, [0.0, 10.0, 30.0])
    v = s.vertical
    np.testing.assert_array_equal(v.cell_bottom_e3, [20.0, 10.0])
    np.testing.assert_array_equal(v.side_kb, [0, 1, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(v.side_e3, [10.0, 10.0, 10.0, 20.0, 10.0, 20.0, 5.0])
    np.testing.assert_array_equal(mesh.nodes_lon[mesh.elem_nodes], [[10, 11, 11, 10], [11, 12, 12, 11]])
    np.testing.assert_array_equal(mesh.nodes_lat[mesh.elem_nodes], [[0, 0, 1, 1]] * 2)
    np.testing.assert_array_equal(mesh.depth, [30, 30, 20, 30, 30, 20])
    np.testing.assert_array_equal(mesh.elem_center_lon, [10.5, 11.5])
    assert "4 wet cells left out" in mesh.reader_data.layout and "all four edges open where wet" in mesh.reader_data.layout


@pytest.mark.parametrize("west", [0.0, -180.0, 100.0])
def test_a_global_grid_shares_the_seam(tmp_path, west):
    """The last cell of a row and the first one share a side and its two corners."""
    b = box(west, 10.0, 36, -60.0, 60.0, 12, lowest=4)
    for form in ("xmitgcm", "gluemncbig"):
        write(tmp_path, form, uniform(0.1, 0.0), b)
        mesh = _mesh(tmp_path)
        s = mesh.sides
        assert s.n_wet == 11 * 36 and mesh.n_nodes == 12 * 36
        first, last = np.arange(11) * 36, np.arange(11) * 36 + 35
        np.testing.assert_array_equal(s.cell_sides[last, 1], s.cell_sides[first, 0])
        np.testing.assert_array_equal(mesh.elem_nodes[last][:, [1, 2]], mesh.elem_nodes[first][:, [0, 3]])
        assert (np.abs(mesh.nodes_lon) <= 180.0).all()
        want = (west + 10.0 * np.arange(36) + 5.0 + 180.0) % 360.0 - 180.0
        np.testing.assert_allclose(mesh.elem_center_lon[:36], want, atol=1e-10)
        assert "periodic in x" in mesh.reader_data.layout


def test_a_regional_box_leaves_out_its_last_column_and_row(tmp_path, regional):
    write(tmp_path, "gluemncbig", uniform(0.1, 0.0), regional)
    mesh = _mesh(tmp_path)
    wet = regional.levels > 0
    assert mesh.sides.n_wet == wet[:-1, :-1].sum()
    out = wet.sum() - wet[:-1, :-1].sum()
    assert f"{out} wet cells left out" in mesh.reader_data.layout
    # one ring of land around the water, none where the raster has no cell
    j, i = divmod(mesh.reader_data.cells[mesh.sides.n_wet:], regional.nx)
    assert sorted(zip(j, i)) == sorted(ISLANDS)
    lon, lat = regional.corners
    assert mesh.nodes_lon.max() == pytest.approx(lon[0, -2]) and mesh.nodes_lat.max() == pytest.approx(
        lat[-2, 0])


def test_a_wide_last_cell_does_not_close_a_box(tmp_path, regional):
    """A last cell as wide as the others together: the first corner is one width away, but back."""
    grid, data = make("gluemncbig", uniform(0.1, 0.0), regional)
    x = np.r_[4.0, 4.0 + 0.01 * np.arange(1, regional.nx)]
    x = np.r_[x, 2 * x[-1] - x[0]]
    rows = np.cos(np.deg2rad(grid.YG.values[:, :1]))
    grid["XG"] = grid.XG.dims, np.broadcast_to(x, grid.XG.shape)
    grid["dxG"] = grid.dxG.dims, 6.37e6 * np.deg2rad(np.r_[np.diff(x), 0.0][:grid.dxG.shape[1]]) * rows
    save(tmp_path, grid, data)
    assert not load_grid(tmp_path / "grid.nc").wrap


def test_the_ring_is_one_cell_wide(tmp_path):
    """Only the land next to water, also across the seam."""
    b = box(0.0, 10.0, 36, -60.0, 60.0, 12)
    b.levels[:] = 0
    b.levels[5, 0] = 3
    write(tmp_path, "xmitgcm", uniform(0.1, 0.0), b)
    cells = _mesh(tmp_path).reader_data.cells
    assert cells[0] == 5 * 36 and sorted(cells[1:]) == sorted(
        36 * j + i for j in (4, 5, 6) for i in (35, 0, 1) if (j, i) != (5, 0))


def _drop(name):
    return lambda g: g.drop_vars(name)


def _cartesian(g):
    return g.assign_coords(XG=g.XG.values * 111e3, YG=g.YG.values * 111e3 + 1e3)


def _partial_top(g):
    h = g.hFacC.values.copy()
    h[0, 2, 2] = 0.5
    return g.assign(hFacC=(g.hFacC.dims, h))


def _under_ice(g):
    h = g.hFacC.values.copy()
    h[0, 2, 2] = 0.0
    return g.assign(hFacC=(g.hFacC.dims, h))


def _pressure(g):
    return g.assign_coords(Zp1=("Zp1", 1e5 - 1e4 * ZW))


REFUSED = {
    "faces": (lambda g: g.expand_dims(face=2), ["XG ('XG',) does not have the dimension 'face'"]),
    "one tile": (lambda g: g.assign_attrs(Nx=24, Ny=10), ["12 x 10 of the 24 x 10", "gluemncbig"]),
    "pascal": (lambda g: g.assign_coords(Z=("Z", g.Z.values, {"units": "Pa"})),
               ["Z is in Pa", "pressure"]),
    "missing": (_drop(["hFacW", "rA"]), ["has no hFacW, rA; it holds", "hFacC"]),
    "records": (lambda g: g.assign(hFacC=g.hFacC.expand_dims(time=2)), ["hFacC has 2 records"]),
    "interfaces": (_pressure, ["the interfaces Zp1", "pressure"]),
    "metres": (_cartesian, ["YG reaches", "a Cartesian grid, index coordinates, or the grid of another"]),
    "indices": (lambda g: g.assign_coords(XG=np.arange(12.0), YG=np.arange(10.0)),
                ["differ from dyG by", "from dxG by", "a Cartesian grid, index coordinates"]),
    "partial top": (_partial_top, ["partial cells above the lowest level: ice shelves are not"]),
    "ice shelf": (_under_ice, ["partial cells above the lowest level: ice shelves are not"]),
    "no water": (lambda g: g.assign(hFacC=0 * g.hFacC), ["no wet cell"]),
}


@pytest.mark.parametrize("case", REFUSED)
def test_refused_grids(tmp_path, regional, capsys, case):
    change, texts = REFUSED[case]
    grid, data = make("xmitgcm", uniform(0.1, 0.0), regional)
    save(tmp_path, change(grid), data)
    _refused(_yaml(tmp_path), capsys, *texts)


def test_a_part_of_a_side_above_its_lowest_level_is_refused(tmp_path, regional, capsys):
    grid, data = make("xmitgcm", uniform(0.1, 0.0), regional)
    grid.hFacW.values[0, 2, 3] = 0.5
    save(tmp_path, grid, data)
    _refused(_yaml(tmp_path), capsys, "hFacW has partial cells above the lowest level")


def test_the_grid_may_be_the_velocity_file_or_a_zarr_store(tmp_path, regional):
    """And its names may be those of a MATLAB-like file."""
    grid, data = make("xmitgcm", uniform(0.1, 0.0), regional)
    save(tmp_path, grid, data)
    want = _mesh_arrays(_mesh(tmp_path))
    xr.merge([grid, data], compat="override").to_netcdf(tmp_path / "all.nc")
    grid.to_zarr(tmp_path / "grid.zarr")
    other = grid.rename({"rA": "RAC", "dxG": "DXG", "dyG": "DYG", "drF": "DRF", "Zp1": "RF"})
    other.to_netcdf(tmp_path / "caps.nc")
    for name in ("all.nc", "grid.zarr", "caps.nc"):
        _same(_mesh_arrays(build_mesh(load_grid(tmp_path / name), "test")), want)


# ---------------------------------------------------------------------------
# known paths
# ---------------------------------------------------------------------------

#: one turn about (5 E, 0 N) in STEPS steps; at rest more than 11 cells from there
STEPS, DT, H = 1000, 600, 0.1
OMEGA = 2.0 * np.pi / (STEPS * DT)
ANGLES = np.deg2rad([10.0, 75.0, 130.0, 200.0, 265.0, 320.0])
RADII = H * np.array([6.0, 6.6, 7.2, 7.8, 8.4, 9.0])
CIRCLE = np.column_stack([5.0 + RADII * np.cos(ANGLES), RADII * np.sin(ANGLES), np.full(6, 4.0)])


def _rotation(x, y):
    return 0.5 * OMEGA * M * M * np.minimum((x - 5.0) ** 2 + y ** 2, (11 * H) ** 2)


@pytest.fixture(scope="module")
def turning():
    return box(3.8, H, 24, -1.2, 1.2, 24, islands=((0, 0), (1, 22), (22, 1), (22, 22)))


def _polar(lon, lat):
    angle = np.unwrap(np.arctan2(lat, lon - 5.0), axis=1)
    return np.hypot(lon - 5.0, lat), angle - angle[:, :1]


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_a_circle_closes(tmp_path, turning, three_d):
    """One counter-clockwise turn: radius, sense and speed; the three forms give one run.
    In 3-D half of the particles go round in the third layer, over partial cells of columns
    of three and four levels; the fourth layer is at rest."""
    seeds = CIRCLE.copy()
    seeds[3:, 2] = 33.0
    outs = []
    for form in FORMS:
        write(tmp_path / form, form, around(_rotation), turning, dt_file=STEPS * DT,
              profile=(1.0, 1.0, 1.0, 0.0))
        outs.append(_track(_yaml(tmp_path / form, seeds, dt=DT, n_steps=STEPS, three_d=three_d)))
    for other in outs[1:]:
        _same(outs[0][0], other[0])
    out, lon, lat = outs[0]
    r, turned = _polar(lon, lat)
    assert (out["status"] == ALIVE).all()
    n = 3 if three_d else 6                             # full layers: a rigid rotation
    # the way through a cell is a chord: up to 0.12 ** 2 / (8 r) degrees inside the circle
    assert np.abs(r[:n] - RADII[:n, None]).max() < 0.0035
    np.testing.assert_allclose(turned[:n, STEPS // 4], 0.5 * np.pi, rtol=0.03)
    np.testing.assert_allclose(turned[:n, -1], 2.0 * np.pi, rtol=0.02)
    if three_d:                                         # the same circle, faster where thinner
        assert np.abs(r[3:] - RADII[3:, None]).max() < 0.01
        assert (turned[3:, -1] > 2.2 * np.pi).all() and (turned[3:, STEPS // 4] > 0.5 * np.pi).all()
        assert np.abs(out["vel_w"]).max() < 1e-12


@pytest.mark.parametrize("west", [0.0, -180.0, 100.0])
@pytest.mark.parametrize("form", ["xmitgcm", "gluemncbig"])
def test_a_jet_goes_round_the_globe_and_back(tmp_path, west, form):
    """Eastward at 2 m/s along three parallels, across the seam and the date line."""
    b = box(west, 10.0, 36, -70.0, 70.0, 14, lowest=4, islands=((0, 3), (13, 30)))
    write(tmp_path, form, uniform(2.0, 0.0), b, dt_file=400 * DAY)
    seeds = [[west + 3.0, 2.0, 0.0], [175.0, -33.0, 0.0], [-7.0, 48.0, 0.0]]
    n, dt = 250, DAY
    _, lon, lat = _track(_yaml(tmp_path, seeds, dt=dt, n_steps=n))
    way = np.unwrap(np.deg2rad(lon), axis=1)
    want = 2.0 * dt * np.arange(n + 1) / (M * np.cos(np.deg2rad(lat[:, :1])))
    np.testing.assert_allclose(np.rad2deg(way - way[:, :1]), want, rtol=1e-3)
    assert (want[:, -1] > 360.0).all() and (np.abs(lon) <= 180.0).all()
    np.testing.assert_allclose(lat, np.broadcast_to(lat[:, :1], lat.shape), atol=1e-9)
    ends = np.column_stack([lon[:, -1], lat[:, -1], np.zeros(3)])
    _, back, _ = _track(_yaml(tmp_path, ends, tag="back", dt=dt, n_steps=n, mode={"time_dir": -1.0},
                              time={"start_time_idx": 1}))
    np.testing.assert_allclose((back[:, -1] - lon[:, 0] + 180.0) % 360.0 - 180.0, 0.0, atol=1e-6)


def test_the_way_out_of_a_box(tmp_path, regional):
    """The last column has no known east side: particles leave at its west side, and what
    mnc's extra column holds changes nothing.  Mutant: the extra column used -> red."""
    seeds = [[5.25, 0.13, 0.0], [5.35, -0.27, 0.0]]
    edge = regional.west + 11 * 0.1                     # the corner of the last column
    outs = []
    for tag, change in (("own", None), ("speed", 1e3), ("none", np.nan)):
        d = tmp_path / tag
        grid, data = make("gluemncbig", uniform(0.5, 0.0), regional, dt_file=20 * 3600)
        if change is not None:
            data["U"][..., -1] = change
            data["V"][:, :, -1] = change
            grid["HFacW"][..., -1] = grid["HFacS"][:, -1] = 1.0
        save(d, grid, data)
        outs.append(_track(_yaml(d, seeds, n_steps=20)))
    _same(outs[0][0], outs[1][0])
    _same(outs[0][0], outs[2][0])
    out, lon, _ = outs[0]
    step = 0.5 * 3600 / M
    for p in range(2):
        inside = int((edge - seeds[p][0]) / step)       # whole steps before the edge
        np.testing.assert_allclose(lon[p, :inside + 1], seeds[p][0] + step * np.arange(inside + 1),
                                   atol=1e-5)
        assert (out["status"][p, :inside] == ALIVE).all()
        assert (out["status"][p, inside:] == OUTSIDE).all()


@pytest.mark.parametrize("u,v", [(-0.4, 0.0), (0.0, 0.4), (0.0, -0.4), (0.25, 0.3)])
def test_a_uniform_flow_in_every_direction(tmp_path, regional, u, v):
    write(tmp_path, "gluemnc", uniform(u, v), regional, dt_file=10 * 3600)
    seeds = [[5.13, 0.03, 0.0], [5.22, -0.12, 0.0]]
    _, lon, lat = _track(_yaml(tmp_path, seeds, n_steps=6))
    t = 3600.0 * np.arange(7)
    np.testing.assert_allclose(lon - lon[:, :1], np.broadcast_to(u * t / M, lon.shape), atol=1e-5)
    np.testing.assert_allclose(lat - lat[:, :1], np.broadcast_to(v * t / M, lat.shape), atol=1e-5)


@pytest.fixture(scope="module")
def flat():
    """Three layers everywhere, the third 18 of 30 m thick: the floor at 48 m."""
    b = box(3.8, H, 24, -1.2, 1.2, 24)
    b.levels[:], b.share[:] = 3, 0.6
    return b


def _spreading(a):
    """u = a x, v = 0."""
    return lambda xa, ya, xb, yb: a * (0.5 * (xa + xb) - 5.0) * (yb - ya) * M * M


def test_a_spreading_flow_sinks(tmp_path, flat):
    """w = a (H0 - z), positive down: x grows like exp(a t), the height above the floor
    falls like exp(-a t)."""
    a, n = 2e-6, 40
    write(tmp_path, "xmitgcm", _spreading(a), flat, true_speed=True, dt_file=n * 3600)
    seeds = np.array([[4.37, -0.03, 12.0], [4.37, 0.03, 40.0], [5.63, 0.03, 31.0], [5.63, 0.0, 17.0]])
    out, lon, _ = _track(_yaml(tmp_path, seeds, n_steps=n, three_d=True))
    grown = np.exp(a * 3600.0 * np.arange(n + 1))
    np.testing.assert_allclose(lon - 5.0, (seeds[:, :1] - 5.0) * grown, rtol=5e-4)
    np.testing.assert_allclose(48.0 - out["z"], (48.0 - seeds[:, 2:]) / grown[1:], rtol=5e-4)


def test_one_partial_column_in_numbers(tmp_path):
    """The hand-made grid, cell (0, 1): 10 m and half of 20 m; speeds W 0.1, 0.2, E 0.3,
    S 0.4, 0.5, N 0.6, 0.7 m/s by level, closed below the first level in the east."""
    grid = _hand_made()
    u, v = np.zeros((1, 2, 2, 3)), np.zeros((1, 2, 2, 3))
    u[0, :, 0, 1], u[0, 0, 0, 2] = (0.1, 0.2), 0.3
    v[0, :, 0, 1], v[0, :, 1, 1] = (0.4, 0.5), (0.6, 0.7)
    data = xr.Dataset({"UVEL": (("time", "Z", "YC", "XG"), u), "VVEL": (("time", "Z", "YG", "XC"), v)},
                      coords={"time": ("time", [0.0], {"units": "seconds"}), "XG": grid.XG, "YG": grid.YG})
    save(tmp_path, grid, data)
    cfg = load_config(str(_yaml(tmp_path, three_d=True)))
    mesh = MitgcmReader.load_mesh(cfg.mesh)
    with MitgcmReader.open_dataset(cfg.data.ncinput, mode_cfg=cfg.mode) as ds:
        vel = MitgcmReader.read_velocities(ds, 0, mesh, cfg.mode)
    np.testing.assert_allclose(vel.u[:, [1, 2, 4, 6]], [[0.1, 0.3, 0.4, 0.6], [0.2, 0.0, 0.5, 0.7]])
    # m3/s by degree: widths .992, .993, 1.002, 1.005; open thickness by level W 10 10, E 10 -,
    # S 10 10, N 10 5; area 1.2e9 m2
    deg = np.deg2rad(1.0) * 6.37e6
    lower = (0.7 * 1.005 * 5 - 0.2 * 0.992 * 10 - 0.5 * 1.002 * 10) * deg
    upper = (0.3 * 0.993 * 10 + 0.6 * 1.005 * 10 - 0.1 * 0.992 * 10 - 0.4 * 1.002 * 10) * deg
    np.testing.assert_allclose(vel.w[:, 1], [(lower + upper) / 1.2e9, lower / 1.2e9, 0.0], rtol=1e-12)


# ---------------------------------------------------------------------------
# an uneven flow: the parts of KELP, the forms of the files
# ---------------------------------------------------------------------------

def _uneven_flow(xa, ya, xb, yb):
    """Another speed on every side, converging and spreading."""
    x, y = xa + xb, ya + yb
    return M * ((0.15 + 0.3 * np.sin(31.0 * x + 47.0 * y)) * (yb - ya)
                - (0.1 + 0.3 * np.cos(29.0 * x - 53.0 * y)) * (xb - xa))


N_RUN = 12
AMP = (1.0, -0.4, 1.3, 0.8, 1.1)
SEEDS = np.column_stack([np.random.default_rng(4).uniform((4.3, -0.7), (5.7, 0.7), (40, 2)),
                         np.random.default_rng(5).uniform(1.0, 55.0, 40)])


def _uneven(folder, turning, form="xmitgcm", **more):
    return make(form, _uneven_flow, turning, amp=AMP, dt_file=3 * 3600, **more)


@pytest.fixture(scope="module")
def uneven(tmp_path_factory, turning):
    """The folder and the uncut run in 3-D with samples and statistics."""
    d = tmp_path_factory.mktemp("uneven")
    grid, data = _uneven(d, turning)
    save(d, grid, data)
    return d, grid, data, _run_uneven(d, "whole")


STATISTICS = {
    "variables": ["THETA"],
    "quantities": {"THETA": {"quantum": 1.0, "max": 1e5}, "w": {"quantum": 1e-7, "max": 0.1}},
    "grids": {"map": {"lonlat": {"lon": [4.0, 6.0, 0.25], "lat": [-1.0, 1.0, 0.25]}}},
    "items": [{"name": "flow", "type": "sums", "by": ["cell"], "grid": "map",
               "quantities": ["u", "v", "w", "THETA"]}]}


def _run_uneven(folder, tag, three_d=True, statistics=True, **more):
    more = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "sample_vars": ["SALT", "ETAN"]},
            **({"statistics": STATISTICS} if statistics else {}), **more}
    more["numerics"] = {"sample_interp": "nearest", **more.get("numerics", {})}     # SALT names one layer
    out, *_ = _track(_yaml(folder, SEEDS, tag=tag, n_steps=N_RUN, three_d=three_d, **more))
    if statistics:
        res = open_statistics(str(folder / f"{tag}_stats.zarr"))
        out.update({f"flow.{v}": res.items["flow"][v].values for v in res.items["flow"].variables})
    return out


def test_samples_are_those_of_the_cell(turning, uneven):
    """SALT names the cell and layer, ETAN the column; statistics read THETA."""
    out = uneven[3]
    ok = out["status"] == ALIVE
    i = np.floor((out["lon"][ok] - turning.west) / H).astype(int)
    j = np.searchsorted(turning.edges, out["lat"][ok], side="right") - 1
    z = out["z"][ok]
    k = np.searchsorted(ZW, z, side="right") - 1
    lev = turning.levels[j, i]
    floor = np.where(lev > 0, ZW[np.maximum(lev - 1, 0)] + turning.share[j, i] * DZ[lev - 1], 0.0)
    np.testing.assert_allclose(out["SALT"][ok], np.where(z < floor, cell_mark(k, j, i) + 0.5, np.nan))
    np.testing.assert_allclose(out["ETAN"][ok], np.where(lev > 0, cell_mark(0, j, i), np.nan))
    assert set(k) == {0, 1, 2, 3} and (k == lev - 1).sum() > 20
    assert np.nansum(out["flow.sum_THETA"]) > 0 and np.nanmax(np.abs(out["vel_w"])) > 1e-5


def test_w_is_that_of_the_model(tmp_path, turning, uneven):
    """W from the open sides equals WVEL (upper faces, positive up), written from the same
    fluxes over the model's areas, at every wet cell."""
    d, _, data, _ = uneven
    cfg = load_config(str(_yaml(d, tag="w", three_d=True)))
    mesh = MitgcmReader.load_mesh(cfg.mesh)
    n = mesh.sides.n_wet
    with MitgcmReader.open_dataset(cfg.data.ncinput, mode_cfg=cfg.mode) as ds:
        w = MitgcmReader.read_velocities(ds, 2, mesh, cfg.mode).w[:, :n]
    model = data.WVEL.values[2].reshape(4, -1)[:, mesh.reader_data.cells[:n]]
    np.testing.assert_allclose(w[:4], -model, atol=1e-15 + 1e-9 * np.abs(model).max())
    assert (w[4] == 0).all() and np.abs(model[0]).max() > 1e-5


def test_a_cut_and_resumed_run(uneven):
    d, *_, whole = uneven
    _same(_run_uneven(d, "cut", numerics={"resume": "auto", "stop_every": 5}), whole)


def test_prefetch(uneven):
    d, *_, whole = uneven
    _same(_run_uneven(d, "ahead", numerics={"prefetch_size": 2}), whole)


def test_the_shared_fields_cache(uneven):
    """The run that writes the cache and the one that reads it, with lists of files."""
    d, *_, whole = uneven
    for tag in ("writes", "reads"):
        _same(_run_uneven(d, tag, numerics={
            "shared_fields_dir": str(d / "cache"), "shared_fields_generation": "one"},
                          data={"ncinput": ["data.nc"]}), whole)
    assert [p for p in (d / "cache").rglob("*") if p.is_file()]


def test_velocity_float32(uneven):
    d, *_, whole = uneven
    out = _run_uneven(d, "single", numerics={"velocity_float32": True})
    np.testing.assert_allclose(out["lon"], whole["lon"], atol=1e-6)
    assert not np.array_equal(out["lon"], whole["lon"])


@pytest.mark.parametrize("land", ["nan", "missing_value"])
def test_land_may_hold_no_number(tmp_path, turning, uneven, land):
    grid, data = _uneven(tmp_path, turning, land=np.nan if land == "nan" else -999.0)
    if land == "missing_value":
        for name in ("UVEL", "VVEL", "THETA", "SALT"):
            data[name].attrs["missing_value"] = -999.0
    save(tmp_path, grid, data)
    _same(_run_uneven(tmp_path, "run"), uneven[3])


def test_a_zarr_store(tmp_path, uneven):
    _, grid, data, whole = uneven
    save(tmp_path, grid, data)
    data.to_zarr(tmp_path / "data.zarr")
    _same(_run_uneven(tmp_path, "run", data={"ncinput": "data.zarr"}), whole)


def _own_files(folder, data, epochs=False):
    """One file per variable and half of the records, some with an epoch of their own."""
    folder.mkdir()
    for part, records in (("b", slice(0, 2)), ("a", slice(2, None))):   # names against time
        for name in ("UVEL", "VVEL", "THETA", "SALT", "ETAN"):
            ds = data[[name]].isel(time=records)
            if epochs and part == "a":
                late = ds.time.values - 86400.0
                ds = ds.assign_coords(time=("time", late, {"units": "seconds since 2020-01-02",
                                                           "calendar": "standard"}))
            ds.to_netcdf(folder / f"{name}_{part}.nc")


@pytest.mark.parametrize("epochs", [False, True])
@pytest.mark.parametrize("how", ["glob", "lists"])
def test_files_of_their_own(tmp_path, uneven, how, epochs):
    """In any order, with an epoch of their own, beside a stream nobody asks for."""
    _, grid, data, whole = uneven
    _own_files(tmp_path / "out", data, epochs)
    xr.Dataset({"MXLDEPTH": (("time", "YC", "XC"), np.ones((3, 2, 2)))}, coords={
        "time": ("time", [1.0, 2.0, 2.0], {"units": "days since 0000-00-00"})}).to_netcdf(
            tmp_path / "out" / "other.nc")
    save(tmp_path, grid, data)
    (tmp_path / "data.nc").unlink()
    files = {"ncinput": "out/*.nc"} if how == "glob" else {
        "ncinput": [f"out/{n}_{p}.nc" for p in "ab" for n in ("SALT", "UVEL", "THETA", "ETAN")],
        "ncinput_v": ["out/VVEL_a.nc", "out/VVEL_b.nc"]}
    _same(_run_uneven(tmp_path, "run", data=files), whole)


def _surface_files(data, form):
    """What a run may hold of the top level only."""
    top = data.isel(Z=[0])
    if form == "a level of size 1":
        return top
    if form == "no level":
        return data.isel(Z=0)
    names = {"Z": "Zmd000001", "Zl": "Zld000001"}                       # a diagnostics stream
    out = top.isel(Zl=[0]).drop_vars(["Z", "Zl"], errors="ignore").rename(names)
    out["ETAN"] = out.ETAN.expand_dims(Zd000001=1, axis=1)
    out["diag_levels"] = "Zmd000001", [1.0]
    return out


@pytest.mark.parametrize("form", ["a level of size 1", "no level", "a diagnostics stream"])
def test_surface_files_in_2d(tmp_path, uneven, form, capsys):
    """The run on the full files, also where a column has one level in the grid; refused in 3-D."""
    d, grid, data, _ = uneven
    want = _run_uneven(d, "top", three_d=False, statistics=False)
    save(tmp_path, grid, _surface_files(data, form))
    _same(_run_uneven(tmp_path, "run", three_d=False, statistics=False), want)
    _refused(_yaml(tmp_path, SEEDS, tag="deep", three_d=True), capsys, "a 3-D run needs all of them")


@pytest.mark.parametrize("form,text", [("depth", "is at 45 m"), ("no level", "is at 45 m"),
                                       ("number", "is level 3")])
def test_another_level_is_refused(tmp_path, uneven, capsys, form, text):
    _, grid, data, _ = uneven
    data = data.isel(Z=2 if form == "no level" else [2])
    if form == "number":
        data = data.drop_vars("Z")
        data["diag_levels"] = "Z", [3.0]
    save(tmp_path, grid, data)
    _refused(_yaml(tmp_path, SEEDS), capsys, "level 1 of the velocities " + text, "from 0 to 10 m")


def _numbered(data, **levels):
    """The variables as diagnostics streams, whose files name only the numbers of the levels."""
    out = {}
    for name, own in levels.items():
        ds = data[[name]].isel({d: 0 for d in ("Zl",) if d in data[name].dims}).drop_vars(
            [d for d in ("Z", "Zl") if d in data[name].coords])
        ds = ds.isel(Z=np.asarray(own) - 1)
        ds["diag_levels"] = "Z", np.asarray(own, float)
        out[name] = ds
    return out


@pytest.mark.parametrize("case", ["V deeper than U", "levels in another order", "one deep level of THETA"])
def test_levels_that_do_not_belong_together_are_refused(tmp_path, uneven, capsys, case):
    """U, V and THETA in streams of their own, as many levels each, but not the same ones."""
    _, grid, data, _ = uneven
    every = [1, 2, 3, 4]
    u, v, t, three_d, text = {
        "V deeper than U": ([1], [3], every, False, "VVEL and UVEL are at different levels"),
        "levels in another order": ([1, 3, 2, 4],) * 2 + (every, True, "level 2 of the velocities is level 3"),
        "one deep level of THETA": (every, every, [3], True, "THETA holds level 3 alone")}[case]
    save(tmp_path, grid, data)
    for name, ds in _numbered(data, UVEL=u, VVEL=v, THETA=t).items():
        (ds.rename(Z="Zmd000001") if name == "THETA" and len(t) == 1 else ds).to_netcdf(tmp_path / f"{name}.nc")
    more = {"mode": {"sample_vars": ["THETA"]}} if t == [3] else {}
    path = _yaml(tmp_path, SEEDS, three_d=three_d, **more,
                 data={"ncinput": ["UVEL.nc", "VVEL.nc", "THETA.nc"]})
    _refused(path, capsys, text)


@pytest.mark.parametrize("three_d", [False, True], ids=["2d", "3d"])
def test_split_files_are_read_by_records(tmp_path, uneven, three_d):
    """One record of a file, in a 2-D run one level of it, not the whole file."""
    _, _, data, _ = uneven
    _own_files(tmp_path / "out", data)
    ds = MitgcmReader.open_dataset(str(tmp_path / "out" / "[UV]*.nc"), mode_cfg=ModeConfig(
        Fdrift2D=not three_d, Fdrift3D=three_d))
    n, k = ds.u.shape[:2]
    assert ds.u.chunks[:2] == ds.v.chunks[:2] == ((1,) * n, (k,) if three_d else (1,) * k)


def test_mnc_surface_height_has_a_level(tmp_path, turning, uneven):
    """Eta of a diagnostics stream, (T, Zd000001, Y, X), beside U in four layers."""
    grid, data = _uneven(tmp_path, turning)
    data["ETAN"] = data.ETAN.expand_dims(Zd000001=1, axis=1)
    save(tmp_path, grid, data)
    _same(_run_uneven(tmp_path, "run"), uneven[3])


def test_one_layer_in_3d(tmp_path, uneven):
    """K = 1: the top layer alone, partly open where the column has one level."""
    _, grid, data, _ = uneven
    save(tmp_path, grid.isel(Z=[0], Zp1=[0, 1]), data.isel(Z=[0]))
    seeds = SEEDS * [1.0, 1.0, 0.1]
    out3, lon3, lat3 = _track(_yaml(tmp_path, seeds, tag="deep", n_steps=N_RUN, three_d=True))
    _, lon2, lat2 = _track(_yaml(tmp_path, seeds, tag="flat", n_steps=N_RUN))
    np.testing.assert_allclose(lon3, lon2, atol=1e-12)
    np.testing.assert_allclose(lat3, lat2, atol=1e-12)
    assert np.nanmax(np.abs(np.diff(out3["z"], axis=1))) > 1e-3


# ---------------------------------------------------------------------------
# time
# ---------------------------------------------------------------------------

def _growing(folder, regional, **more):
    """u = t / day, three daily records."""
    grid, data = make("gluemnc", uniform(1.0, 0.0), regional, amp=(0.0, 1.0, 2.0), **more)
    save(folder, grid, data)


@pytest.mark.parametrize("units,calendar,time", [
    ("s", None, {}), ("seconds", None, {}), ("seconds since 2020-01-01", "standard", DATED), (
        "seconds since 2020-02-28", "noleap", {**DATED, "start_date": "2020-03-01T00:00"})])
def test_time_axes(tmp_path, regional, units, calendar, time):
    """Numbers without a date, dates and a calendar without 29 February (a day after the first
    record): the path under a speed that grows by 1 m/s a day."""
    _growing(tmp_path, regional, units=units, calendar=calendar)
    first = DAY if calendar == "noleap" else 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, lon, _ = _track(_yaml(tmp_path, [4.55, 0.13, 0.0], n_steps=4, time=time))
    t = first + 3600.0 * np.arange(5)
    np.testing.assert_allclose(lon[0] - 4.55, (t ** 2 - first ** 2) / (2 * DAY * M), atol=1e-5)


@pytest.mark.parametrize("averaging,half", [("instant", 0.0), ("mean", 0.5), ("unset", 0.5)])
def test_means_lie_half_an_interval_earlier(tmp_path, regional, averaging, half):
    """At the stamp of the second record a mean of U = 1 m/s is half a day old."""
    _growing(tmp_path, regional)
    path = _yaml(tmp_path, [4.55, 0.13, 0.0], n_steps=1, data={"time_averaging": averaging},
                 time={**DATED, "start_date": "2020-01-02T00:00"})
    if averaging == "unset":
        with pytest.warns(UserWarning, match="MITgcm stamps the averages .* END .* assuming 'mean'"):
            _, lon, _ = _track(path)
    else:
        _, lon, _ = _track(path)
    speed = 1.0 + half + 0.5 / 24.0                         # in the middle of the step
    np.testing.assert_allclose((lon[0, 1] - 4.55) * M / 3600.0, speed, rtol=1e-3)


def test_the_iteration_number_as_time(tmp_path, regional):
    """xmitgcm without ``delta_t``: seconds that are the iterations, a warning."""
    grid, data = make("xmitgcm", uniform(0.1, 0.0), regional, units="seconds", dt_file=100)
    data["iter"] = "time", np.array([0, 100])
    save(tmp_path, grid, data)
    with pytest.warns(RuntimeWarning, match="iteration number, not seconds; .* delta_t"):
        _track(_yaml(tmp_path, [4.55, 0.13, 0.0], dt=50, n_steps=1))


def test_times_that_differ_are_refused(tmp_path, uneven, capsys):
    _, grid, data, _ = uneven
    save(tmp_path, grid, data.drop_vars("VVEL"))
    v = data[["VVEL"]]
    for tag, other, text in (
            ("shift", v.assign_coords(time=("time", v.time.values + 60.0, v.time.attrs)),
             "the first difference is record 0: 2020-01-01T00:01"),
            ("short", v.isel(time=slice(0, 4)), "VVEL has 4 records and UVEL 5; the first difference "
                                                "is record 4: missing")):
        other.to_netcdf(tmp_path / f"{tag}.nc")
        _refused(_yaml(tmp_path, SEEDS, data={"ncinput_v": f"{tag}.nc"}), capsys, text)


def test_two_streams_of_one_variable_are_refused(tmp_path, uneven, capsys):
    _, grid, data, _ = uneven
    save(tmp_path, grid, data)
    data[["THETA"]].isel(time=slice(1, 3)).to_netcdf(tmp_path / "data2.nc")
    _refused(_yaml(tmp_path, SEEDS, data={"ncinput": "data*.nc"}, mode={"sample_vars": ["THETA"]}),
             capsys, "the times of THETA in 2 files do not increase")


# ---------------------------------------------------------------------------
# boundaries and poles
# ---------------------------------------------------------------------------

def test_an_open_boundary_with_water_beyond_it(tmp_path, regional):
    """``maskInC`` 0 from column 9 on: a particle ends at the boundary, not at the end of the
    arrays.  On land the mask is 0 as well: a particle at the coast stays there."""
    mask = regional.levels > 0
    mask[:, 9:] = False
    b = regional
    grid, data = write(tmp_path, "xmitgcm", uniform(0.5, 0.0), b, inside=mask, dt_file=20 * 3600)
    row = b.edges[3] + 0.3 * (b.edges[4] - b.edges[3])
    seeds = [[4.4 + 0.85, 0.03, 0.0], [4.4 + 0.35, row, 0.0]]       # west of (3, 4), an island
    out, lon, _ = _track(_yaml(tmp_path, seeds, n_steps=20))
    step = 0.5 * 3600 / M
    inside = int(0.05 / step)
    assert (out["status"][0, :inside] == ALIVE).all() and (out["status"][0, inside:] == OUTSIDE).all()
    assert (out["status"][1] == ALIVE).all() and lon[1, -1] == pytest.approx(4.8, abs=0.02)
    mesh = _mesh(tmp_path)
    assert mesh.sides.n_wet == mask[:-1, :-1].sum()
    ring = divmod(mesh.reader_data.cells[mesh.sides.n_wet:], 12)    # the islands, not the water beyond
    assert sorted(zip(*ring)) == sorted(ISLANDS)
    # the side toward the water beyond keeps its levels
    u = np.arange(120).reshape(10, 12)[:, 9]
    keep = np.isin(u, mesh.reader_data.used)
    np.testing.assert_array_equal(
        mesh.reader_data.side_levels[np.isin(mesh.reader_data.used, u)],
        (grid.hFacW.values[:, keep, 9] > 0).sum(0))


def test_first_row_and_column_without_the_mask(tmp_path, regional):
    """Without ``maskInC`` the first row, and the first column of a box, may be an open boundary
    of the model, where continuity gives a false vertical velocity: they are left out, and the
    layout says so.  A grid that closes in longitude keeps its first column."""
    for name, b, closes in (("box", regional, False), ("globe", box(0.0, 10.0, 36, -60.0, 60.0, 12, lowest=4), True)):
        write(tmp_path / name, "xmitgcm", uniform(0.5, 0.0), b, inside=None)
        mesh = _mesh(tmp_path / name)
        water = b.levels > 0
        wet = water.copy()
        wet[[0, -1]] = False
        if not closes:
            wet[:, [0, -1]] = False
        np.testing.assert_array_equal(mesh.reader_data.cells[:mesh.sides.n_wet], np.flatnonzero(wet))
        n = int(water[0].sum() if closes else water[0].sum() + water[1:, 0].sum())
        assert (f"no maskInC: {n} wet cells of the first row or column" in mesh.reader_data.layout) == (n > 0)
        write(tmp_path / f"{name}_mask", "xmitgcm", uniform(0.5, 0.0), b)
        assert "maskInC" not in _mesh(tmp_path / f"{name}_mask").reader_data.layout


def _to_pole(lon, lat):
    """The sphere turned so that (5 E, 0 N) becomes the north pole."""
    a, b = np.deg2rad(lon - 5.0), np.deg2rad(lat)
    x, y, z = np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)
    return np.rad2deg(np.arctan2(y, -z)), np.rad2deg(np.arcsin(np.clip(x, -1.0, 1.0)))


def test_over_the_pole(tmp_path, turning, capsys):
    """The same box at the equator and, turned as a whole, over the pole: the same path.
    Without ``mesh.rotation`` it is refused."""
    seeds = np.array([[4.4, -0.14, 0.0], [4.5, 0.31, 0.0], [4.3, -0.45, 0.0]])
    flow = uniform(0.5, 0.12)
    write(tmp_path / "equator", "gluemnc", flow, turning, dt_file=60 * 3600)
    write(tmp_path / "pole", "gluemnc", flow, turning, dt_file=60 * 3600,
          corners=_to_pole(*turning.corners))
    _, lon, lat = _track(_yaml(tmp_path / "equator", seeds, n_steps=60))
    turned = np.column_stack([*_to_pole(seeds[:, 0], seeds[:, 1]), seeds[:, 2]])
    _refused(_yaml(tmp_path / "pole", turned), capsys, "wet cells lie at a pole",
             "set mesh.rotation: fesom2")
    out, x, y = _track(_yaml(tmp_path / "pole", turned, n_steps=60, mesh={"rotation": "fesom2"}))
    assert (out["status"] == ALIVE).all() and y.max() > 89.97
    want, there = (np.stack(p) for p in ((_to_pole(lon, lat)), (x, y)))

    def xyz(p):
        a, b = np.deg2rad(p)
        return np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)])
    apart = np.rad2deg(np.linalg.norm(xyz(want) - xyz(there), axis=0))
    assert apart.max() < 2e-3 and (lon[:, -1] - lon[:, 0] > 0.5).all()      # 1 / 50 of a cell


# ---------------------------------------------------------------------------
# other parts of KELP
# ---------------------------------------------------------------------------

def test_flow_sampler(tmp_path, turning):
    write(tmp_path, "xmitgcm", uniform(0.3, -0.2), turning)
    rng = np.random.default_rng(3)
    lon, lat = rng.uniform((4.3, -0.7), (5.7, 0.7), (50, 2)).T
    with FlowSampler(str(_yaml(tmp_path, three_d=True, time=DATED))) as sampler:
        u, v, *_ = sampler.velocity(lon, lat, np.full(50, 4.0))
        bed = sampler.bed_depth(lon, lat)
    np.testing.assert_allclose(u, 0.3, rtol=1e-3)
    np.testing.assert_allclose(v, -0.2, rtol=1e-3)
    i, j = ((lon - turning.west) / H).astype(int), np.searchsorted(turning.edges, lat) - 1
    lev = turning.levels[j, i]
    np.testing.assert_allclose(bed, ZW[lev - 1] + turning.share[j, i] * DZ[lev - 1], rtol=1e-12)


def test_seeds_by_transport(tmp_path, flat, monkeypatch):
    """Across a meridian: speed times the depth of the partial column times the length."""
    path = Path(__file__).resolve().parents[1] / "utils" / "seed_by_transport.py"
    spec = importlib.util.spec_from_file_location("seed_by_transport_mitgcm", path)
    tool = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, tool)
    spec.loader.exec_module(tool)
    write(tmp_path, "gluemncbig", uniform(0.3, 0.0), flat, true_speed=True)
    _yaml(tmp_path, three_d=True, n_steps=2, time=DATED)
    job = tmp_path / "job.yaml"
    job.write_text(yaml.safe_dump({
        "config": "run.yaml", "depth_edges": [0.0, 10.0, 30.0, 60.0], "release_sec": [0],
        "section": {"inline": [{"name": "line", "coords": [[5.03, -0.5], [5.03, 0.5]]}]},
        "max_piece_km": 5.0, "max_transport": 1.0e5, "output": "seeds.dat"}))
    assert tool.main([str(job)]) == 0
    rows = np.loadtxt(tmp_path / "seeds.dat")
    np.testing.assert_allclose(np.abs(rows[:, 4].sum()), 0.3 * 48.0 * M, rtol=2e-3)


def test_a_grain_sinks_by_the_water_of_its_cell(tmp_path, flat):
    """``buoyancy`` with Stokes' law in water at rest: temperature between the centres of the layers,
    to the bed (the lowest layer ends at 48 m).  Red with the temperature of the layer (1.5.0)."""
    grid, data = make("gluemnc", uniform(0.0, 0.0), flat, dt_file=40 * 3600)
    temp = np.array([20.0, 12.0, 6.0, 2.0])
    for name, a in (("Temp", temp), ("S", np.full(4, 35.0))):
        data[name] = data[name].dims, np.broadcast_to(a[:, None, None], data[name].shape).copy()
    data["Temp"].attrs["units"] = "degC"                            # mnc's S has no units
    save(tmp_path, grid, data)
    law = {**LAW, "temp_var": "Temp", "salt_var": "S"}
    n, dt = 30, 900
    out, *_ = _track(_yaml(tmp_path, [5.03, 0.03, 1.0], dt=dt, n_steps=n, three_d=True,
                           modules={"buoyancy": law}))
    z = [1.0]
    for _ in range(n):
        here = np.interp(z[-1], [5.0, 20.0, 39.0], temp[:3])
        z.append(min(z[-1] + float(_grain_speed(here, 35.0, z[-1])) * dt, 48.0 - 1e-3))
    np.testing.assert_allclose(out["z"][0], z[1:], rtol=1e-9)
    assert z[-1] == 48.0 - 1e-3 and z[5] < 30.0


def test_wind_on_a_2d_run(tmp_path, turning):
    write(tmp_path, "xmitgcm", uniform(0.2, 0.0), turning, dt_file=6 * 3600)
    t0 = float((np.datetime64("2020-01-01") - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
    sd.wind_file(tmp_path / "wind.nc", t0 + 21600.0 * np.arange(2), 10.0, -5.0,
                 lon=np.arange(0.0, 10.1, 0.5), lat=np.arange(-3.0, 3.1, 0.5))
    path = _yaml(tmp_path, [4.63, 0.21, 0.0], n_steps=6, modules={
        "windage": {"stream": "wind", "wind_factor": 0.03}},
        data={"aux_streams": {"wind": sd.stream(tmp_path / "wind.nc", sd.WIND_ROLES)}})
    _, lon, lat = _track(path)
    np.testing.assert_allclose((lon[0, -1] - 4.63) * M / 21600.0, 0.5, rtol=1e-3)
    np.testing.assert_allclose((lat[0, -1] - 0.21) * M / 21600.0, -0.15, rtol=1e-3)


@pytest.mark.parametrize("how", ["glob", "list"])
def test_the_record_interval_of_a_module_scalar(tmp_path, flat, capsys, how):
    """The stamps come from the files that hold the scalar, in the order of their times:
    silent with a key of 5 days, a warning with 4."""
    grid, data = make("xmitgcm", uniform(0.0, 0.0), flat, amp=(1.0,) * 4, dt_file=5 * DAY)
    data["DIN"] = data.THETA.dims, np.full(data.THETA.shape, 2.0), {"units": "mmol m-3"}
    save(tmp_path, grid, data[["UVEL", "VVEL"]])
    data[["DIN"]].isel(time=slice(0, 2)).to_netcdf(tmp_path / "tracer_b.nc")
    data[["DIN"]].isel(time=slice(2, 4)).to_netcdf(tmp_path / "tracer_a.nc")
    files = "[dt]*a*.nc" if how == "glob" else ["tracer_a.nc", "data.nc", "tracer_b.nc"]
    module = {"din_var": "DIN", "tau": 5.0, "w_max": 100.0, "surface_outcome": "clamp_alive",
              "bed_outcome": "clamp_alive"}
    more = dict(three_d=True, dt=3600, n_steps=300, data={"ncinput": files})
    path = _yaml(tmp_path, [5.03, 0.03, 1.0], modules={"regulated_sinking": module}, **more)
    assert kelp(["info", str(path)]) == 0
    assert "regulated_sinking" in capsys.readouterr().out
    assert interval_warnings(path) == []
    path = _yaml(tmp_path, [5.03, 0.03, 1.0], tag="short", modules={
        "regulated_sinking": {**module, "max_bgc_interval_s": 4.0 * DAY}}, **more)
    (text,) = interval_warnings(path)
    assert "records 0 and 1 (2020-01-01T00:00:00 .. 2020-01-06T00:00:00) is 5 days" in text


# ---------------------------------------------------------------------------
# refusals of a run
# ---------------------------------------------------------------------------

def _names(**new):
    return lambda d: d.rename(new)


def _add_mass(d):
    return d.drop_vars("UVEL").assign(UVELMASS=d.UVEL)


RUNS = {
    "sigma_layer": (None, {"mode": {"sigma_layer": 5}}, ["mode.sigma_layer"]),
    "sigma_mean": (None, {"mode": {"sigma_mean": True}}, ["mode.sigma_mean"]),
    "var_w": (None, {"mode": {"var_w": "WVEL", "var_eta": "ETAN"}}, ["mode.var_w, mode.var_eta"]),
    "w_positive": (None, {"mode": {"w_positive": "up"}}, ["mode.w_positive"]),
    "crop": (None, {"mesh": {"crop_bbox": [4.5, 5.0, -0.2, 0.2]}}, ["mesh.crop_bbox"]),
    "w file": (None, {"data": {"ncinput_w": "data.nc"}}, ["data.ncinput_w is not used"]),
    "WVEL": (None, {"mode": {"sample_vars": ["WVEL"]}}, ["WVEL has the levels Zl, U has Z"]),
    "UVEL": (None, {"mode": {"sample_vars": ["UVEL"]}}, ["UVEL", "lies on the sides or corners"]),
    "VVEL": (None, {"mode": {"sample_vars": ["VVEL"]}}, ["VVEL", "lies on the sides or corners"]),
    "no scalar": (None, {"mode": {"sample_vars": ["PTRACER"]}}, ["'PTRACER'", "which hold UVEL"]),
    "typo": (None, {"mode": {"var_u": "UVELL"}}, ["mode.var_u: 'UVELL' is not in the files"]),
    "mass": (_add_mass, {}, ["UVELMASS is the velocity times hFac", "divide UVELMASS by hFacW and "
                             "VVELMASS by hFacS of the grid file where these are above zero"]),
    "no V": (lambda d: d.drop_vars("VVEL"), {}, ["set mode.var_v; where V has files of its own, set "
                                                "data.ncinput_v"]),
    "V by name": (lambda d: d.drop_vars("VVEL"), {"mode": {"var_v": "VVEL"}},
                  ["mode.var_v: 'VVEL' is not in the files", "of its own, set data.ncinput_v"]),
    "folder": (None, {"data": {"ncinput": "."}}, ["data.ncinput: ", "is a folder; give its files, "]),
    "folder of V": (None, {"data": {"ncinput_v": "."}}, ["data.ncinput_v: ", "/*.nc"]),
    "mass by name": (lambda d: d.assign(UVELMASS=d.UVEL), {"mode": {"var_u": "UVELMASS"}},
                     ["UVELMASS is the velocity times hFac"]),
    "two": (lambda d: d.assign(U=d.UVEL), {}, ["the files hold UVEL and U; set mode.var_u"]),
    "none": (_names(VVEL="V_north"), {}, ["none of VVEL, V, vVeltave", "set mode.var_v"]),
    "size": (lambda d: d.isel(XC=slice(0, 9), XG=slice(0, 9)), {}, ["the grid 10 x 12 cells"]),
    "place": (lambda d: d.assign_coords(XG=d.XG + 0.1), {}, ["XG of the velocities is not that of"]),
    "levels of V": (lambda d: d.assign(VVEL=d.VVEL.isel(Z=0, drop=True)), {}, ["with the same levels"]),
    "no time": (lambda d: d.isel(time=0), {}, ["the first one must be the time"]),
}


@pytest.mark.parametrize("case", RUNS)
def test_refused_runs(tmp_path, regional, capsys, case):
    change, more, texts = RUNS[case]
    grid, data = make("xmitgcm", uniform(0.1, 0.0), regional)
    save(tmp_path, grid, data if change is None else change(data))
    _refused(_yaml(tmp_path, [4.55, 0.13, 0.0], **more), capsys, *texts)


def test_a_grid_without_levels(tmp_path, regional, capsys):
    """2-D runs; refused in 3-D."""
    grid, data = make("xmitgcm", uniform(0.1, 0.0), regional)
    save(tmp_path / "full", grid, data)
    save(tmp_path, grid.isel(Z=0).drop_vars("Zp1"), data)
    _same(*(_track(_yaml(d, [4.55, 0.13, 0.0]))[0] for d in (tmp_path / "full", tmp_path)))
    _refused(_yaml(tmp_path, tag="deep", three_d=True), capsys, "hFacC of the grid file has no levels")


def test_a_gap_at_an_open_side_is_refused(tmp_path, regional, capsys):
    """In the first record before any output; in a later one when it is read."""
    for record, day in ((0, "2020-01-01"), (1, "2020-01-02")):
        grid, data = make("xmitgcm", uniform(0.1, 0.0), regional)
        data.UVEL.values[record, 0, 5, 5] = np.nan
        save(tmp_path / day, grid, data)
        path = _yaml(tmp_path / day, [4.55, 0.13, 0.0])
        text = f"U has no number at 1 open sides in the record of {day}"
        if record == 0:
            _refused(path, capsys, text)
        else:
            with pytest.raises(ValueError, match=text):
                kelp(["run", str(path)])


@pytest.mark.parametrize("three_d", [False, True])
def test_the_end_counts_the_particles_at_rest(tmp_path, regional, capsys, three_d):
    """One seed in the water, one on an island, which ends as outside, and, in 3-D, one below the
    floor; those outside the mesh are not among them."""
    write(tmp_path, "xmitgcm", uniform(0.1, 0.0), regional)
    mesh = _mesh(tmp_path)
    land = int(np.flatnonzero(mesh.sides.cell_levels == 0)[0])
    seeds = [[4.55, 0.13, 1.0], [mesh.elem_center_lon[land], mesh.elem_center_lat[land], 0.0],
             [4.55, 0.13, 5000.0], [50.0, 0.0, 0.0]]
    with pytest.warns(UserWarning):
        _track(_yaml(tmp_path, seeds, three_d=three_d, n_steps=2))
    said = capsys.readouterr().out
    assert "1 started in a land cell of the mesh\n" in said
    assert ("    alive: 1 are below the floor of their cell, where the velocity is zero\n" in said
            ) == three_d
    _track(_yaml(tmp_path, seeds[:1], tag="wet", three_d=three_d, n_steps=2))
    assert "    alive:" not in capsys.readouterr().out


def test_what_info_and_the_output_say(tmp_path, regional, capsys):
    write(tmp_path, "gluemnc", uniform(0.1, 0.0), regional)
    path = _yaml(tmp_path, [4.55, 0.13, 1.0], three_d=True)
    assert kelp(["info", str(path)]) == 0
    said = capsys.readouterr().out
    layout = _mesh(tmp_path).reader_data.layout
    assert f"mesh layout: {layout}" in said and "5 interfaces" in said
    assert ("10 x 12 cells (rows x columns), 4 levels, all four edges open where wet, "
            "thicknesses of the grid file (at rest)") in layout
    _track(path)
    attrs = xr.open_zarr(tmp_path / "run.zarr", decode_times=False).attrs
    assert (attrs["uv_interp"], attrs["mesh_type"], attrs["mesh_layout"]) == ("side", "mitgcm", layout)
