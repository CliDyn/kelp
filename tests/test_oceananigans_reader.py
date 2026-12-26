"""The Oceananigans reader (``mesh.type: oceananigans``) on synthetic output files.

The files come from ``tests/_oceananigans_files.py``, which knows nothing of the reader: the
thicknesses, the lengths and w follow the formulas of the model.  Each test names in its docstring
the change of the source (mutant) that turns it red.
"""
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import MeshConfig, ModeConfig, load_config
from kelp.core.side_grid import E, N, S, W
from kelp.readers import _open_run_dataset, load_run_mesh
from kelp.readers.oceananigans.reader import OceananigansReader as Reader
from kelp.writers import load_trajectories
from tests._oceananigans_files import (DEL, ETA, LAT_C, LON_C, LON_F, PHI, Box, make, model_w,
                                       stretches)

HOUR, DAY = 3600.0, 86400.0
ZW = np.array([0.0, 10.0, 30.0, 60.0])
SECOND = np.timedelta64(1, "s")


def _box(floor, *, west=5.0, dlon=0.25, south=50.0, dlat=1.0, zw=ZW):
    """Rows of a degree at 50 N: the areas of two rows differ by 2 %."""
    floor = np.atleast_2d(np.asarray(floor, float))
    ny, nx = floor.shape
    return Box(west + dlon * np.arange(nx + 1), south + dlat * np.arange(ny + 1), np.asarray(zw), floor)


#: 3 x 4 cells: full depth, floors inside the layers 1 and 2, one layer alone, land
FLOOR = np.array([[60.0, 60.0, 25.0, 60.0],
                  [60.0, 45.0, 60.0, 0.0],
                  [8.0, 60.0, 60.0, 60.0]])


def _speeds(b, records=1, seed=2, walls=True):
    """Random speeds; 0 at the outer sides with ``walls``."""
    (ny, nx), K, rng = b.shape, b.zw.size - 1, np.random.default_rng(seed)
    u = 0.2 * rng.normal(size=(records, K, ny, b.lon_f.size))
    v = 0.2 * rng.normal(size=(records, K, ny + 1, nx))
    if walls:
        v[:, :, [0, -1]] = 0.0
        if not b.around:
            u[..., [0, -1]] = 0.0
    return u, v


def _open(path, *, three_d=True, mode=None, data=None, **options):
    """``(mesh, dataset, mode)`` as a run opens them."""
    from kelp.core.config import AppConfig, DataConfig
    config = AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d, **(mode or {})),
                       mesh=MeshConfig(type="oceananigans", meshpath=str(path), options=options),
                       data=DataConfig(ncinput=data or str(path), time_averaging="instant"))
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    Reader.prepare(mesh, ds, mode_cfg=config.mode)
    return mesh, ds, config.mode


def _cells(mesh, b):
    """Row and column of the wet elements."""
    n = mesh.sides.n_wet
    east = (mesh.elem_center_lon[:n] - b.lon_f[0]) % 360.0
    return (np.searchsorted(b.lat_f, mesh.elem_center_lat[:n]) - 1,
            np.searchsorted(b.lon_f - b.lon_f[0], east) - 1)


def _side_thickness(mesh):
    s, z = mesh.sides, mesh.sides.vertical
    k = np.arange(z.zw.size - 1)[:, None]
    n = np.where(s.closed_sides, 0, mesh.reader_data.side_levels)
    return np.where(k < n, np.where(k == z.side_kb, z.side_e3, np.diff(z.zw)[:, None]), 0.0)


# ---------------------------------------------------------------------------
# the mesh
# ---------------------------------------------------------------------------

def test_layers_are_turned_over(tmp_path):
    """The file counts its layers from the floor: speeds, interfaces, thicknesses by hand.
    Mutants: the layers of the speeds not turned over; the larger of the two cells on a side."""
    b = _box([[60.0, 45.0]])
    u = np.zeros((1, 3, 1, 3))
    u[0, :, 0, 1] = 0.1, 0.2, 0.3
    make(tmp_path / "a.nc", b, u, np.zeros((1, 3, 2, 2)))
    mesh, ds, mode = _open(tmp_path / "a.nc")
    s, z = mesh.sides, mesh.sides.vertical
    np.testing.assert_array_equal(z.zw, ZW)
    np.testing.assert_array_equal(ds["z"], [5.0, 20.0, 45.0])
    np.testing.assert_array_equal(s.cell_levels[:2], [3, 3])
    np.testing.assert_allclose(z.cell_bottom_e3[:2], [30.0, 15.0], rtol=1e-6)
    side = s.cell_sides[0, E]
    assert side == s.cell_sides[1, W]
    np.testing.assert_allclose(_side_thickness(mesh)[:, side], [10.0, 20.0, 15.0], rtol=1e-6)
    np.testing.assert_allclose(Reader.read_velocities(ds, 0, mesh, mode).u[:, side], [0.1, 0.2, 0.3], rtol=1e-6)


def test_thickness_and_measures_of_every_cell_and_side(tmp_path):
    """Partial cells on both sides, one layer alone, land: against the arrays of the model.
    Mutant: the thickness of the lowest common layer taken from the neighbour only."""
    b = _box(FLOOR)
    make(tmp_path / "a.nc", b, *_speeds(b))
    mesh, _, _ = _open(tmp_path / "a.nc")
    s, (j, i) = mesh.sides, _cells(mesh, b)
    assert s.n_wet == np.count_nonzero(FLOOR) == 11
    c, tu, tv = (a[::-1] for a in b.thickness())
    tu[..., [0, -1]] = tv[:, [0, -1]] = 0.0                         # walls
    got = _side_thickness(mesh)
    for side, want, width in ((W, tu[:, j, i], b.dy_u[j, i]), (E, tu[:, j, i + 1], b.dy_u[j, i + 1]),
                              (S, tv[:, j, i], b.dx_v[j, i]), (N, tv[:, j + 1, i], b.dx_v[j + 1, i])):
        ids = s.cell_sides[:s.n_wet, side]
        np.testing.assert_allclose(got[:, ids], want, atol=1e-5)
        np.testing.assert_allclose(s.side_width[ids], width, rtol=1e-6)
    np.testing.assert_allclose(s.cell_area[:s.n_wet], b.area[j, i], rtol=1e-6)
    np.testing.assert_allclose(s.az_columns[1][:s.n_wet], FLOOR[j, i], rtol=1e-6)


def test_n_plus_one_faces(tmp_path):
    """No cell of a box is lost, and a ring of land closes it.  Mutant: the last column dropped."""
    b = _box(np.full((3, 4), 60.0))
    make(tmp_path / "a.nc", b, *_speeds(b))
    mesh, _, _ = _open(tmp_path / "a.nc")
    s = mesh.sides
    assert s.n_wet == 12 and mesh.n_elements == 5 * 6
    np.testing.assert_allclose([mesh.nodes_lon.min(), mesh.nodes_lon.max()], [4.75, 6.25])
    j, i = _cells(mesh, b)
    edge = s.closed_sides[s.cell_sides[:12]]
    for side, on in ((W, i == 0), (E, i == 3), (S, j == 0), (N, j == 2)):
        np.testing.assert_array_equal(edge[:, side], on)


def test_columns_around_the_earth_close(tmp_path):
    """As many faces as cells: the east side of the last column is the west side of the first.
    Mutant: the columns taken as a box."""
    b = Box(-180.0 + 45.0 * np.arange(8), np.array([-10.0, 0.0, 10.0]), ZW, np.full((2, 8), 60.0), True)
    u, v = _speeds(b)
    make(tmp_path / "a.nc", b, u, v)
    mesh, ds, mode = _open(tmp_path / "a.nc")
    s, (j, i) = mesh.sides, _cells(mesh, b)
    assert s.n_wet == 16
    for row in (0, 1):
        first, last = (np.flatnonzero((j == row) & (i == c))[0] for c in (0, 7))
        assert s.cell_sides[first, W] == s.cell_sides[last, E]
        got = Reader.read_velocities(ds, 0, mesh, mode).u[:, s.cell_sides[last, E]]
        np.testing.assert_allclose(got, u[0, :, row, 0], rtol=1e-6)
    assert "periodic in x; walls: south, north;" in Reader.mesh_layout(mesh)


def test_walls_and_open_edges(tmp_path):
    """A side of the edge with a speed in one of six uneven records is open, the others are walls;
    the edge is as thick as its cell.  Mutants: all open; only the first, middle and last record."""
    b = _box(np.where(np.arange(12).reshape(3, 4) == 0, 45.0, 60.0))
    u, v = np.zeros((13, 3, 3, 5)), np.zeros((13, 3, 4, 4))
    u[4, 1, :2, 0] = 0.1                                # west: the rows 0 and 1, at a third of the records
    v[6, 0, 3, :] = -0.1                                # north: in the middle one
    u[1, :, :, 4] = 0.1                                 # east: in a record that is not looked at
    make(tmp_path / "a.nc", b, u, v)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # the speeds are those of the grid file
        mesh, ds, mode = _open(tmp_path / "a.nc")
    s, (j, i) = mesh.sides, _cells(mesh, b)
    closed = s.closed_sides[s.cell_sides[:s.n_wet]]
    np.testing.assert_array_equal(closed[i == 0, W], j[i == 0] == 2)
    assert not closed[j == 2, N].any() and closed[j == 0, S].all() and closed[i == 3, E].all()
    corner = s.cell_sides[np.flatnonzero((i == 0) & (j == 0))[0], W]
    np.testing.assert_allclose(_side_thickness(mesh)[:, corner], [10.0, 20.0, 15.0], rtol=1e-6)
    np.testing.assert_allclose(Reader.read_velocities(ds, 4, mesh, mode).u[:, corner], [0, 0.1, 0], rtol=1e-6)
    assert ("walls: east, south; open: west (2 of 3 sides), north;") in Reader.mesh_layout(mesh)


def test_flow_through_a_wall_of_the_grid_file_is_refused(tmp_path):
    """The grid from a file of the start at rest, the speeds of another one cross its edge."""
    b = _box(np.full((3, 4), 60.0))
    u, v = np.zeros((1, 3, 3, 5)), np.zeros((1, 3, 4, 4))
    make(tmp_path / "grid.nc", b, u, v)
    make(tmp_path / "a.nc", b, u + 0.1, v)
    with pytest.raises(ValueError, match="west 3 sides, east 3 sides in the record of 2024-01-01.*, but the "
                                         "speeds there are 0 in mesh.meshpath, a wall.*one record is enough"):
        _open(tmp_path / "grid.nc", data=str(tmp_path / "a.nc"))


@pytest.mark.parametrize("three_d", [True, False])
def test_flow_through_a_wall_in_a_later_record_is_refused(tmp_path, three_d):
    """Water crosses the east edge in two of twelve records, none of them among the six that are
    looked at: the run stops at the first of them, and does not close the edge.  The record given
    as the grid file opens it.  Mutant: closed sides set to 0 without a look."""
    b = _box(np.full((3, 4), 60.0))
    u, v = np.zeros((12, 3, 3, 5)), np.zeros((12, 3, 4, 4))
    u[8:10, :, :, 4] = 2.0
    made = make(tmp_path / "a.nc", b, u, v)
    mesh, ds, mode = _open(tmp_path / "a.nc", three_d=three_d)
    assert not Reader.read_velocities(ds, 7, mesh, mode).u.any()
    with pytest.raises(ValueError, match="east 3 sides in the record of 2024-01-01T08"):
        Reader.read_velocities(ds, 8, mesh, mode)
    made.isel(time=slice(8, 9)).to_netcdf(tmp_path / "grid.nc")
    mesh, ds, mode = _open(tmp_path / "grid.nc", data=str(tmp_path / "a.nc"), three_d=three_d)
    assert Reader.read_velocities(ds, 8, mesh, mode).u.max() == pytest.approx(2.0)


def test_land_is_not_taken_from_zeros(tmp_path):
    """A lake at rest stays water, also in a file without the masks of version 0.96.20.
    Mutants: land from u = v = 0; the floor compared with the bottom of the layer."""
    b = _box(np.where(FLOOR == 25.0, 30.0, FLOOR))          # one floor exactly on an interface
    zero = np.zeros((1, 3, 3, 5)), np.zeros((1, 3, 4, 4))
    levels = []
    for name, peripheral in (("a.nc", True), ("b.nc", False)):
        make(tmp_path / name, b, *zero, peripheral=peripheral)
        mesh, _, _ = _open(tmp_path / name)
        j, i = _cells(mesh, b)
        got = np.zeros((3, 4), int)
        got[j, i] = mesh.sides.cell_levels[:mesh.sides.n_wet]
        levels.append(got)
        np.testing.assert_allclose(_side_thickness(mesh).sum(), b.thickness()[1][..., 1:-1].sum()
                                   + b.thickness()[2][:, 1:-1].sum(), rtol=1e-6)
    np.testing.assert_array_equal(levels[0], [[3, 3, 2, 3], [3, 3, 3, 0], [1, 3, 3, 3]])
    np.testing.assert_array_equal(*levels)


def test_a_rotated_frame(tmp_path):
    """``mesh.rotation`` moves the corners, not the speeds.  Mutant: the angles not used."""
    b = _box(FLOOR)
    make(tmp_path / "a.nc", b, *_speeds(b))
    meshes = [Reader.load_mesh(MeshConfig(type="oceananigans", meshpath=str(tmp_path / "a.nc"), rotation=r))
              for r in (None, "fesom2")]
    assert not np.allclose(meshes[0].nodes_lat, meshes[1].nodes_lat)
    np.testing.assert_array_equal(meshes[0].sides.side_width, meshes[1].sides.side_width)
    assert meshes[1].rotation_angles is not None


# ---------------------------------------------------------------------------
# w and the moving layers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("moving", [False, True], ids=["static", "moving"])
def test_w_of_the_model(tmp_path, moving):
    """w from continuity is the w of the model, layers at rest and moving.
    Mutants: the mean of eta weighted by the areas; the surface not closed; the speeds not times
    the stretch of the side."""
    b = _box(FLOOR)
    u, v = _speeds(b)
    eta = np.random.default_rng(5).uniform(-2.0, 2.0, (1, 3, 4)) if moving else None
    make(tmp_path / "a.nc", b, u, v, eta=eta, moving=moving)
    mesh, ds, mode = _open(tmp_path / "a.nc")
    vel = Reader.read_velocities(ds, 0, mesh, mode)
    j, i = _cells(mesh, b)
    raw = xr.open_dataset(tmp_path / "a.nc", decode_times=False)
    n = mesh.sides.n_wet
    want = raw["w"].values[0, ::-1][:, j, i]
    assert np.abs(want).max() > 1e-6
    np.testing.assert_allclose(-vel.w[:, :n], want, atol=2e-6 * np.abs(want).max(), rtol=0)
    assert (vel.stretch is not None) == moving
    if moving:
        J = stretches(b, np.where(FLOOR > 0, eta[0], 0.0))[0]
        np.testing.assert_allclose(vel.stretch[:n], J[j, i], rtol=1e-6)
        assert (mesh.sides.moving.side_thickness, *vel.w[0]) == ("column", *np.zeros(mesh.n_elements))
        np.testing.assert_allclose([mesh.sides.moving.least, mesh.sides.moving.most],
                                   [min(J.min(), 1.0), max(J.max(), 1.0)], rtol=1e-6)


def _yaml(folder, seeds=((5.3, 50.5, 5.0),), *, tag="run", dt=600, n_steps=6, three_d=True, **more):
    """Seeds and configuration of a run in ``folder``; ``more`` are sections."""
    raw = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
           "mesh": {"type": "oceananigans", "meshpath": "a.nc"},
           "data": {"ncinput": "a.nc", "inicloud": f"{tag}.dat", "time_averaging": "instant",
                    "output_path": f"{tag}.zarr"},
           "time": {"start_time_idx": 0, "n_steps": n_steps}}
    for key, value in more.items():
        raw[key] = {**raw.get(key, {}), **value}
    raw = {s: {k: v for k, v in d.items() if v != "unset"} for s, d in raw.items()}
    np.savetxt(folder / f"{tag}.dat", np.atleast_2d(seeds), fmt="%.17g")
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def _track(path):
    assert kelp(["run", str(path)]) == 0
    return dict(load_trajectories(load_config(str(path)).data.output_path))


def _swell(b, eta, rate):
    """The speeds that raise an even surface by ``rate`` (m/s), in through the east side."""
    h = b.floor[0, 0] + eta
    per_row = rate[:, None, None] * b.area[None] / (b.dy_u[None, :, :1] * h[:, None, None])
    u = -np.concatenate([np.zeros((len(eta), b.shape[0], 1)), np.cumsum(per_row, axis=2)], 2)
    return np.repeat(u[:, None], b.zw.size - 1, 1), np.zeros((len(eta), b.zw.size - 1, b.shape[0] + 1, b.shape[1]))


def test_moving_run(tmp_path, capsys):
    """A flat basin that fills and empties through one edge: a particle keeps its place in the
    column, and its depth follows the surface.  The first, the middle and the last record are at
    mean water.  Mutants: ``eta`` not handed on (J = 1); only those three looked at."""
    b = _box(np.full((2, 4), 60.0))
    t = np.arange(13) * HOUR
    eta = 6.0 * np.sin(2 * np.pi * t / (12 * HOUR))
    rate = 6.0 * 2 * np.pi / (12 * HOUR) * np.cos(2 * np.pi * t / (12 * HOUR))
    make(tmp_path / "a.nc", b, *_swell(b, eta, rate), eta=eta[:, None, None] * np.ones((1, 2, 4)), moving=True)
    seeds = [[5.05, 50.5, z] for z in (3.0, 25.0, 50.0)]
    out = _track(_yaml(tmp_path, seeds, n_steps=36))
    said = capsys.readouterr().out
    assert "moving layers: J from 0.95000 to 1.08660 (6 of 13 records), side thickness: column rule" in said
    J = 1.0 + np.interp(600.0 * np.arange(1, 37), t, eta) / 60.0
    np.testing.assert_allclose(out["z"], np.array([[3.0], [25.0], [50.0]]) * J, rtol=2e-5)
    attrs = xr.open_zarr(tmp_path / "run.zarr", decode_times=False).attrs
    assert (attrs["moving_layers"], attrs["side_thickness"]) == ("yes", "column")
    assert "layers move with eta (r axes)" in attrs["mesh_layout"]


def test_the_speeds_of_the_ice_are_refused(tmp_path, capsys):
    """Mutant: ``keep_gaps`` unknown to the reader, a crash with a traceback."""
    b = _box(FLOOR)
    ice = np.full((3, b.zw.size - 1, *b.shape), 0.5)
    make(tmp_path / "a.nc", b, *(np.repeat(a, 3, 0) for a in _speeds(b)), scalars={"T": ice, "S": ice})
    path = _yaml(tmp_path, three_d=False, mode={"var_u": "u", "var_v": "v"},
                 modules={"sea_ice": {"conc_var": "T", "conc_units": "1"}})
    why = "the speeds of the sea ice cannot be the velocity of the run"
    assert kelp(["info", str(path)]) == 1
    assert why in capsys.readouterr().err
    with pytest.raises(ValueError, match=why):
        kelp(["run", str(path)])


def test_moving_without_eta_warns(tmp_path):
    """At rest, with the Julia line that adds eta; nothing is said in 2-D.
    Mutant: the warning dropped."""
    b = _box(FLOOR)
    make(tmp_path / "a.nc", b, *_speeds(b), moving=True)
    with pytest.warns(RuntimeWarning, match=r"at rest.*eta = model\.free_surface\.displacement"):
        mesh, ds, mode = _open(tmp_path / "a.nc")
    assert mesh.sides.moving is None and Reader.read_velocities(ds, 0, mesh, mode).stretch is None
    assert "axes of moving layers (r), but no eta in this file" in Reader.mesh_layout(mesh)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _open(tmp_path / "a.nc", three_d=False)


def test_moving_layers_off(tmp_path):
    """``mesh.moving_layers: off``: the layers at rest, w with the motion of the surface.
    Mutant: the option not read."""
    b = _box(FLOOR)
    u, v = _speeds(b)
    make(tmp_path / "a.nc", b, u, v, eta=np.full((1, 3, 4), 1.0), moving=True)
    mesh, ds, mode = _open(tmp_path / "a.nc", moving_layers="off")
    vel, (j, i) = Reader.read_velocities(ds, 0, mesh, mode), _cells(mesh, b)
    assert mesh.sides.moving is None and vel.stretch is None and "eta" not in ds
    c, tu, tv = b.thickness()
    want = model_w(b, np.where(tu > 0, u[0, ::-1], 0), np.where(tv > 0, v[0, ::-1], 0))[::-1][:, j, i]
    np.testing.assert_allclose(-vel.w[:, :mesh.sides.n_wet], want, atol=2e-6 * np.abs(want).max())
    assert "layers at rest (mesh.moving_layers: off)" in Reader.mesh_layout(mesh)


def test_a_surface_below_the_floor_is_refused(tmp_path):
    """Named with its record and place."""
    b = _box(FLOOR)
    eta = np.zeros((2, 3, 4))
    eta[1, 2, 0] = -8.5                                                 # the floor lies at 8 m
    u, v = _speeds(b, 2)
    make(tmp_path / "a.nc", b, u, v, eta=eta, moving=True)
    with pytest.raises(ValueError, match=r"in 1 cells of the record of 2024-01-01T01.*at 5\.1250, 52\.5"):
        _open(tmp_path / "a.nc")


# ---------------------------------------------------------------------------
# the clock
# ---------------------------------------------------------------------------

def _clock(tmp_path, *, options=None, times=None, **more):
    b = _box(FLOOR)
    n = 3 if times is None else len(times)
    make(tmp_path / "a.nc", b, *_speeds(b, n), times=times, **more)
    return _open(tmp_path / "a.nc", **(options or {}))[1]["time"]


def test_start_date_of_the_file(tmp_path):
    """Mutant: the attribute not read."""
    time = _clock(tmp_path, start="2023-02-28T12:00:00")
    np.testing.assert_array_equal(time, np.datetime64("2023-02-28T12", "ns") + 3600 * SECOND * np.arange(3))


def test_time_origin_of_the_configuration(tmp_path, capsys):
    """The key gives the date where the file has none, also unquoted in the YAML; it stands in the
    record of the run only when it is set.  Mutant: the key not handed to the opening."""
    from kelp.readers._declare import record_mesh_section
    time = _clock(tmp_path, start=None, options={"time_origin": "2022-06-01"})
    assert time.values[0] == np.datetime64("2022-06-01")
    path = _yaml(tmp_path, mesh={"time_origin": "ORIGIN"},
                 time={"start_date": "2022-06-01T00:30", "start_time_idx": "unset"}, n_steps=2)
    path.write_text(path.read_text().replace("ORIGIN", "2022-06-01T00:00:00"))
    config = load_config(str(path))
    assert config.mesh.options["time_origin"] == "2022-06-01T00:00:00"
    assert record_mesh_section(config.mesh)["time_origin"] == "2022-06-01T00:00:00"
    assert not {"time_origin", "moving_layers"} & set(record_mesh_section(MeshConfig(type="oceananigans")))
    _track(path)
    units = xr.open_zarr(tmp_path / "run.zarr", decode_times=False)["time"].attrs["units"]
    assert units.startswith("seconds since 2022-06-01")
    assert "origin 2022-06-01T00:00:00 (mesh.time_origin)" in Reader.mesh_layout(load_run_mesh(Reader, config))


def test_a_clock_without_a_date(tmp_path):
    """Seconds stay numbers; a run by records works, a date does not."""
    time = _clock(tmp_path, start=None)
    np.testing.assert_array_equal(time, [0.0, 3600.0, 7200.0])
    _track(_yaml(tmp_path, n_steps=2))
    with pytest.raises(ValueError, match="start_date"):
        kelp(["run", str(_yaml(tmp_path, tag="date", time={"start_date": "2024-01-01T00:00",
                                                          "start_time_idx": "unset"}))])


def test_a_clock_with_dates(tmp_path):
    """The model run by a DateTime clock writes its own epoch; ``mesh.time_origin`` is refused."""
    kw = {"start": None, "units": "seconds since 2000-01-01 00:00:00", "times": [DAY, 2 * DAY]}
    assert _clock(tmp_path, **kw).values[0] == np.datetime64("2000-01-02")
    with pytest.raises(ValueError, match=r"the files hold dates .*remove mesh\.time_origin"):
        _clock(tmp_path, options={"time_origin": "2000-01-01"}, **kw)


def _mean_file(tmp_path, window=DAY, name="a.nc", days=range(4), speed=None):
    """Daily means, stamped at the end; the first record is the start.  The speed is constant
    below the start record of 9 m/s."""
    b = _box(np.full((3, 4), 60.0))
    n = len(days)
    u, v = np.zeros((n, 3, 3, 5)), np.zeros((n, 3, 4, 4))
    u[..., 1:-1] = np.where(np.asarray(days) == 0, 9.0, np.asarray(days))[:, None, None, None]
    make(tmp_path / name, b, u, v, times=DAY * np.asarray(days, float), window=window)


def test_means(tmp_path, capsys):
    """The start record is gone, and each mean lies half a window before its stamp.
    Mutant: the record kept."""
    _mean_file(tmp_path)
    path = _yaml(tmp_path, data={"time_averaging": "mean"})
    assert kelp(["info", str(path)]) == 0
    said = capsys.readouterr()
    assert ("means over 1 day, stamped at the end; the first record (2024-01-01 00:00:00, a snapshot of the "
            "start) is left out") in said.out
    assert "means over 1 day; origin 2024-01-01T00:00:00 (start_date of the file)" in said.out
    mesh, ds, mode = _open(tmp_path / "a.nc")
    assert ds["u"].attrs["cell_methods"] == "time: mean"
    np.testing.assert_array_equal(ds["time"], np.array(["2024-01-02", "2024-01-03", "2024-01-04"], "M8[ns]"))
    np.testing.assert_allclose(Reader.read_velocities(ds, 0, mesh, mode).u.max(), 1.0)
    from kelp.readers import extract_time_info, run_record_axis
    times = run_record_axis(*extract_time_info(ds), 3, time_averaging="mean",
                            window=ds.attrs["averaging_window"])[0]
    np.testing.assert_allclose(times, np.array([-0.5, 0.5, 1.5]) * DAY)         # from 2024-01-02


def test_means_in_parts(tmp_path):
    """``_part1.nc``, ``_part2.nc``: joined in time order, one start record in all; the record
    interval of a sampled variable is read from the same records.  Mutant: one record of every
    file left out."""
    _mean_file(tmp_path, name="run_part2.nc", days=range(3, 5))
    _mean_file(tmp_path, name="run_part1.nc", days=range(3))
    mesh, ds, _ = _open(tmp_path / "run_part1.nc", data=str(tmp_path / "run_part*.nc"), mode={"sample_vars": ["T"]})
    assert list(ds["time"].dt.day.values) == [2, 3, 4, 5] and ds["T"].sizes["time"] == 4
    config = SimpleNamespace(mesh=MeshConfig(type="oceananigans"),
                             data=SimpleNamespace(ncinput=str(tmp_path / "run_part*.nc")))
    seen = []
    for path, opener in Reader.variable_files(config, "T"):
        with opener() as one:
            seen.append((Path(path).name, list(one["time"].dt.day.values)))
    assert seen == [("run_part1.nc", [2, 3]), ("run_part2.nc", [4, 5])]


def test_means_taken_as_snapshots_warn(tmp_path, capsys):
    """The reader says of u what the file says of its records, so the check of every run speaks up.
    Mutant: ``cell_methods`` not set."""
    _mean_file(tmp_path)
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        kelp(["info", str(_yaml(tmp_path))])
    text = " ".join(str(w.message) for w in told) + "".join(capsys.readouterr())
    assert "are means, taken here as snapshots" in text


@pytest.mark.parametrize("days, window, first", [
    ((0, 1), DAY, "2024-01-01T12"), ((0, 1, 3), DAY, "2024-01-01T12"),
    (range(4), 2 * HOUR, "2024-01-01T23")], ids=["one mean", "a missing mean", "a short window"])
def test_the_window_of_the_file_places_the_means(tmp_path, capsys, days, window, first):
    """Half the window that the file declares before the stamp, whatever lies between the records;
    so do ``kelp info``, a start by date and the statistics' reference velocity.
    Mutant: half the interval to the record before."""
    from kelp.readers import run_clock_start
    _mean_file(tmp_path, window=window, days=days)
    path = _yaml(tmp_path, data={"time_averaging": "mean", "output_path": "run.nc"},
                 time={"on_exhausted": "cycle", "n_steps": 1})
    with warnings.catch_warnings(record=True) as told:
        warnings.simplefilter("always")
        assert kelp(["info", str(path)]) == 0
        said = capsys.readouterr()
        assert kelp(["run", str(path)]) == 0
    assert "too early" not in said.err + "".join(str(w.message) for w in told)
    run, = (x for x in said.out.splitlines() if x.startswith("  Run:"))
    assert f"{first[:10]} {first[11:]}:00:00 -> " in run
    assert run.endswith("one record, at the centre of its window (mean); the only record is held "
                        "for the whole run" if len(days) == 2 else
                        "records at the centres of their windows, half a window before the stamps (mean)")
    with xr.open_dataset(tmp_path / "run.nc") as ds:
        assert ds["time"].values[0] == np.datetime64(first) + np.timedelta64(600, "s")
    config = load_config(str(path))
    opened = _open_run_dataset(Reader, load_run_mesh(Reader, config), config)
    raw = (opened["time"].values - opened["time"].values[0]) / np.timedelta64(1, "s")
    np.testing.assert_allclose(run_clock_start(config, opened, dt=600.0)[0], raw - window / 2)


# ---------------------------------------------------------------------------
# scalars and 2-D
# ---------------------------------------------------------------------------

def test_scalars_of_the_cells(tmp_path):
    """T is that of the cell and the layer, NaN below the floor; eta is one of the surface; S comes
    from a file of its own.  Mutant: the layers of a scalar not turned over."""
    b = _box(FLOOR)
    u, v = _speeds(b, 2)
    make(tmp_path / "a.nc", b, u, v, eta=np.arange(24.0).reshape(2, 3, 4), change=lambda d: d.drop_vars("S"))
    make(tmp_path / "s.nc", b, u, v)
    config = load_config(str(_yaml(tmp_path, mode={"sample_vars": ["T", "eta", "S"]},
                                   data={"ncinput_scalars": "s.nc"})))
    mesh = load_run_mesh(Reader, config)
    ds = _open_run_dataset(Reader, mesh, config)
    got = Reader.read_scalar_fields(ds, 1, mesh, ["T", "eta", "S"], config.mode)
    j, i = _cells(mesh, b)
    n = mesh.sides.n_wet
    k = np.arange(3)[:, None]
    want = np.where(k < mesh.sides.cell_levels[:n], 1000.0 * k + 4 * j + i, np.nan)
    np.testing.assert_array_equal(got["T"][:, :n], want)
    np.testing.assert_array_equal(got["S"][:, :n], want + 0.5)
    np.testing.assert_array_equal(got["eta"][:n], 12.0 + 4 * j + i)
    assert np.isnan(got["T"][:, n:]).all()


def _surface_only(z):
    """u and v of the top level alone, on an axis of their own."""
    def change(d):
        for name in "uv":
            da = d[name].isel({f"{z}_aac": slice(-1, None)}).rename({f"{z}_aac": f"{z}_aac_2"})
            d = d.drop_vars(name).assign({name: da})
        return d
    return change


def test_a_2d_run_takes_the_top_layer(tmp_path):
    """From all layers, from a file with the top level of the speeds, and from one whose grid has
    the top level alone.  Mutant: the first layer of the file."""
    b = _box(FLOOR)
    u, v = _speeds(b)
    make(tmp_path / "a.nc", b, u, v)
    make(tmp_path / "top.nc", b, u, v, change=_surface_only("z"))
    make(tmp_path / "one.nc", b, u, v, change=lambda d: d.isel(z_aac=slice(-1, None), z_aaf=slice(-1, None)))
    seen = []
    for name in ("a.nc", "top.nc", "one.nc"):
        mesh, ds, mode = _open(tmp_path / name, three_d=False)
        assert ds["u"].dims == ("time", "y", "xg") and mesh.sides.n_wet == 11
        seen.append(Reader.read_velocities(ds, 0, mesh, mode).u)
    j, i = _cells(mesh, b)
    np.testing.assert_allclose(seen[0][mesh.sides.cell_sides[:11, E]],
                               np.where(b.thickness()[1][-1] > 0, u[0, 0], 0)[j, i + 1], rtol=1e-6)
    for other in seen[1:]:
        np.testing.assert_array_equal(seen[0], other)


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def _refused(folder, capsys, *texts, name="a.nc", three_d=True, change=None, floor=FLOOR, data=None, make_more=None,
             **more):
    """``kelp info`` and ``kelp run`` refuse, before any output, with the texts."""
    b = _box(floor)
    make(folder / name, b, *_speeds(b, 2), change=change, **(make_more or {}))
    path = _yaml(folder, three_d=three_d, mesh={"meshpath": name, **more.pop("mesh", {})},
                 data={"ncinput": name, **(data or {})}, **more)
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 1
    said = capsys.readouterr().err
    with pytest.raises(Exception) as err:
        kelp(["run", str(path)])
        raise SystemExit("the run was not refused")
    for text in texts:
        assert text in said, said
        assert text in str(err.value)
    assert not (folder / "run.zarr").exists()


def test_the_names_before_0_96_are_refused(tmp_path, capsys):
    old = {LON_F: "xF", LON_C: "xC", f"{PHI}_afa": "yF", LAT_C: "yC", "z_aaf": "zF", "z_aac": "zC"}
    _refused(tmp_path, capsys, "the names xC, yC, zC are those of Oceananigans before 0.96, without the grid in "
             "the file; write the output again with 0.96 or later", change=lambda d: d.rename(old))


def test_a_box_in_metres_is_refused(tmp_path, capsys):
    box = {LON_F: "x_faa", LON_C: "x_caa", f"{PHI}_afa": "y_afa", LAT_C: "y_aca"}
    _refused(tmp_path, capsys, "the grid is a box in metres (x_caa, y_aca): it has no place on the Earth; only "
             "LatitudeLongitudeGrid is supported", change=lambda d: d.rename(box))


def test_a_curvilinear_grid_is_refused(tmp_path, capsys):
    curved = {LON_F: "i_faa", LON_C: "i_caa", f"{PHI}_afa": "j_afa", LAT_C: "j_aca"}
    _refused(tmp_path, capsys, "only LatitudeLongitudeGrid is supported; this file has a curvilinear grid "
             "(i_caa, j_aca)", change=lambda d: d.rename(curved))


def test_the_file_of_one_rank_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "a_rank0.nc is the file of one rank; join the ranks first", name="a_rank0.nc")


@pytest.mark.parametrize("missing,text", [
    ([f"{DEL}y_fca", f"{DEL}x_cfa"], "is not in the file: write it with include_grid_metrics = true"),
    (["bottom_height"], "bottom_height is not in the file: write it with include_grid_metrics = true; a run "
                        "without an immersed boundary (a flat floor everywhere) has none")])
def test_a_file_without_its_grid_is_refused(tmp_path, capsys, missing, text):
    _refused(tmp_path, capsys, text, change=lambda d: d.drop_vars(missing))


def test_halo_cells_are_refused(tmp_path, capsys):
    """The attribute is the one the writer sets with ``with_halos = true``."""
    said = {"output_includes_halos": "The outputs include data from the halo regions of the grid."}
    _refused(tmp_path, capsys, "the file holds halo cells; write it with with_halos = false",
             change=lambda d: d.assign_attrs(said))


@pytest.mark.parametrize("cut,text", [
    ({LON_F: slice(0, 3), LON_C: slice(0, 3)}, "3 columns of cells with 3 faces that do not close around the Earth"),
    ({f"{PHI}_afa": slice(0, 2), LAT_C: slice(0, 2)}, "2 rows of cells with 2 faces, 3 are needed")])
def test_a_part_of_the_grid_is_refused(tmp_path, capsys, cut, text):
    """The writer gives a cut-out as many faces as cells: its last cell has no far side."""
    _refused(tmp_path, capsys, text, "(indices of the writer)", change=lambda d: d.isel(cut))


def test_an_ice_shelf_is_refused(tmp_path, capsys):
    def shelf(d):
        dry = d["peripheral_nodes_ccc"].copy()
        dry[-1, 1, :3] = 1.0
        return d.assign(peripheral_nodes_ccc=dry)
    _refused(tmp_path, capsys, "3 columns have land above water (an ice shelf): not supported", change=shelf)


def test_one_level_of_the_speeds_is_refused_in_3d(tmp_path, capsys):
    _refused(tmp_path, capsys, "u holds 1 of 3 levels; a 3-D run needs all of them", change=_surface_only("z"))


def test_a_grid_of_one_level_is_refused_in_3d(tmp_path, capsys):
    _refused(tmp_path, capsys, "holds 1 level without both interfaces of each",
             change=lambda d: d.isel(z_aac=slice(-1, None), z_aaf=slice(-1, None)))


def test_a_deeper_level_is_refused_in_2d(tmp_path, capsys):
    def deep(d):
        for name in "uv":
            da = d[name].isel(z_aac=slice(0, 1)).rename(z_aac="z_aac_2")
            d = d.drop_vars(name).assign({name: da})
        return d
    _refused(tmp_path, capsys, "begin at 45 m, those of mesh.meshpath at 5 m", "not the top level, which a 2-D run",
             change=deep, three_d=False)


def test_two_dates_are_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "mesh.time_origin 2023-01-01T00:00:00 differs from start_date 2024-01-01T00:00:00 of "
             "the file; remove the key", mesh={"time_origin": "2023-01-01"})


def test_stamp_options_without_dates_name_the_origin(tmp_path, capsys):
    _refused(tmp_path, capsys, "Give the date of second 0 in mesh.time_origin, or remove the stamp options",
             change=lambda d: d.drop_attrs(deep=False), data={"time_averaging": "unset", "time_stamp": "instant", "time_window": "1 h"})


def test_an_origin_that_is_no_date_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "mesh.time_origin 'spring' is no date", mesh={"time_origin": "spring"})


def test_only_the_start_record_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "the file holds only the snapshot of the start, no mean",
             change=lambda d: d.isel(time=slice(0, 1)), make_more={"window": DAY})


@pytest.mark.parametrize("more,text", [
    ({"mode": {"var_w": "w", "sigma_mean": True}}, "does not support mode.sigma_mean, mode.var_w: a 2-D run uses "
                                                   "the top level, and W comes from the fluxes"),
    ({"data": {"ncinput_w": "a.nc"}}, "data.ncinput_w is not used by mesh.type oceananigans")])
def test_the_w_of_the_file_is_refused(tmp_path, capsys, more, text):
    _refused(tmp_path, capsys, text, **more)


@pytest.mark.parametrize("name,text", [("w", "lies on the interfaces of the layers"),
                                       ("v", "lies on the sides or corners of the cells")])
def test_a_sample_away_from_the_centres_is_refused(tmp_path, capsys, name, text):
    _refused(tmp_path, capsys, text, mode={"sample_vars": [name]})


def test_speeds_at_the_centres_are_refused(tmp_path, capsys):
    """An output such as ``@at (Center, Center, Center) u`` under the name u."""
    _refused(tmp_path, capsys, "u (", "lies at (Center, Center, Center); the reader needs the speeds of the model "
             "on the cell sides", change=lambda d: d.drop_vars("u").assign(u=d["T"]))


def test_a_file_without_v_is_refused(tmp_path, capsys):
    _refused(tmp_path, capsys, "v is not in the files, which hold", "set mode.var_v; where v has files of its own, "
             "set data.ncinput_v", change=lambda d: d.drop_vars("v"))


def test_files_of_another_grid_are_refused(tmp_path, capsys):
    b = _box(FLOOR, west=6.0)
    make(tmp_path / "other.nc", b, *_speeds(b, 2))
    _refused(tmp_path, capsys, "the axis xg of the velocities (5 points from 6 to 7) is not that of mesh.meshpath",
             "files of another grid", data={"ncinput": "other.nc"})


def test_own_names_of_the_user(tmp_path):
    """``mode.var_u``, ``var_v``, ``var_eta``, and eta under the Greek name of the model.
    Mutant: ``var_eta`` not read."""
    b = _box(FLOOR)
    u, v = _speeds(b)
    names = {"eta": "zos", "u": "uo", "v": "vo"}
    kw = {"eta": np.full((1, 3, 4), 0.5), "moving": True}
    make(tmp_path / "a.nc", b, u, v, change=lambda d: d.rename(names), **kw)
    make(tmp_path / "b.nc", b, u, v, change=lambda d: d.rename(eta=ETA), **kw)
    a, _, _ = _open(tmp_path / "a.nc", mode={"var_u": "uo", "var_v": "vo", "var_eta": "zos"})
    c, _, _ = _open(tmp_path / "b.nc")
    assert a.sides.moving == c.sides.moving and a.sides.moving.most > 1.0


def test_w_source(tmp_path, capsys):
    """``zero``: the speeds of the sides and the thickness of the layers stay, w is 0.  ``file``: the
    reader computes w.  Mutants: the key not read; ``computes_w`` missing in the declaration."""
    b = _box(FLOOR)
    eta = 0.5 * np.ones((2, *b.shape))
    make(tmp_path / "a.nc", b, *_speeds(b, 2), eta=eta, moving=True)
    vel = []
    for key in (None, "zero"):
        mesh, ds, mode = _open(tmp_path / "a.nc", mode={"w_source": key})
        vel.append(Reader.read_velocities(ds, 1, mesh, mode))
        ds.close()
    np.testing.assert_array_equal(vel[0].u, vel[1].u)
    np.testing.assert_array_equal(vel[0].stretch, vel[1].stretch)
    assert vel[0].w.any() and not vel[1].w.any() and vel[0].w.shape == vel[1].w.shape
    _refused(tmp_path, capsys, "mesh.type 'oceananigans' reads no vertical velocity, it computes it",
             mode={"w_source": "file"})
