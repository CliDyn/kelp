"""The warning about a time step in which particles cross more than one cell, on meshes with
velocities on the cell sides (``kelp.side_checks.long_step_text``)."""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from kelp import readers
from kelp.core.io import VelocityField
from kelp.side_checks import LONG_STEP_SHARE, long_step_text
from tests._shelf_case import kelp
from tests.test_nemo_cgrid3d import D, DZ, K, NX, NY, _write_case
from tests.test_side_grid import CS, NODES, WET, _block, _block_3d

#: the block of test_side_grid with cells of 3 m (west to east) by 2 m; sides that run
#: south to north are 2 m long
UPRIGHT = [2, 3, 4, 7, 8, 9]
WIDTH = np.full(12, 3.0)
WIDTH[UPRIGHT] = 2.0
SIZES = dict(side_width=WIDTH, cell_area=np.r_[np.full(WET, 6.0), 0.0])


def _text(sides, speeds, dt, *, stretch=None, temporal_interp=True, **mesh):
    """The warning for ``speeds``: ``{side: m/s}``, or an array ``(K, S)`` of a 3-D record."""
    if isinstance(speeds, dict):
        u, w = np.zeros(sides.n_sides), None
        u[list(speeds)] = list(speeds.values())
    else:
        u, w = speeds, np.zeros((len(speeds) + 1, sides.cell_levels.size))
    vel = VelocityField(u=u, v=np.empty(0), eta=np.empty(0), w=w, uv_layout="side", stretch=stretch)
    return long_step_text(SimpleNamespace(sides=sides, **mesh), vel, dt, temporal_interp)


@pytest.mark.parametrize("side, seconds", [(3, 3.0), (5, 2.0)])
def test_a_cell_crossed_exactly(side, seconds):
    """At 1 m/s the 3 m from west to east take 3 s, the 2 m from south to north 2 s, against the
    axis of the cell as along it.  Both cells of the side count, the dry cell does not."""
    grid = _block(**SIZES)
    for speed in (1.0, -1.0):
        assert _text(grid, {side: speed}, 0.999 * seconds) is None
        assert "in 2 of 4 cells a particle" in _text(grid, {side: speed}, 1.001 * seconds)


def test_a_turned_tile_takes_the_width_along_the_flow():
    """Cell 1 lies in a tile turned by 90 degrees: the side it shares with cell 0 is its south
    side.  The flow through it still has the 3 m of the cell before it."""
    turned = CS.copy()
    turned[1] = [6, 1, 3, 4]
    grid = _block(**SIZES, cell_sides=turned)
    assert _text(grid, {3: 1.0}, 2.999) is None
    assert "in 2 of 4 cells" in _text(grid, {3: 1.0}, 3.001)


def test_a_land_side_does_not_slow_the_cell():
    """The west side of cell 0 is land.  What counts is the speed at its open side, not a mean
    of the two."""
    closed = np.arange(12) == 2
    assert "up to 1.5 cells" in _text(_block(**SIZES, closed_sides=closed), {3: 1.0}, 4.5)


def test_layers_below_the_floor_are_no_cells():
    """Seven wet layers in four columns.  Cell 3 is 2 m thick in its lowest layer, side 9 too."""
    grid = _block_3d()
    speeds = np.zeros((2, 12))
    speeds[1, 9] = 1.0                                      # 2 m wide cells
    assert _text(grid, speeds, 1.999) is None
    assert "in 1 of 7 cells (every layer counted)" in _text(grid, speeds, 2.001)


def test_moving_layers_give_back_the_speed():
    """The record holds speed times stretch; at J = 0.5 the water runs twice as fast."""
    speeds = np.zeros((2, 12))
    speeds[0, 3] = 0.5
    J = np.array([0.5, 0.5, 1.0, 1.0, 1.0])
    assert _text(_block_3d(), speeds, 1.999, stretch=J) is None
    assert "in 2 of 7 cells" in _text(_block_3d(), speeds, 2.001, stretch=J)


def test_a_mesh_without_sizes_takes_them_from_its_corners():
    from kelp.core.geometry import R_EARTH_STANDARD
    lon = np.array([0, 3, 6, 0, 3, 6, 0, 3, 6, 9, 9]) * 1e-2
    lat = 60.0 + np.array([0, 0, 0, 2, 2, 2, 4, 4, 4, 0, 2]) * 1e-2
    mesh = dict(elem_nodes=NODES, nodes_lon=lon, nodes_lat=lat, _elem_areas=None,
                r_earth=R_EARTH_STANDARD)
    grid = _block(side_width=np.empty(0), cell_area=np.empty(0))
    for side, metres in ((3, 111195 * 0.03 * np.cos(np.deg2rad(60.01))), (5, 111195 * 0.02)):
        assert _text(grid, {side: 1.0}, 0.998 * metres, **mesh) is None
        assert "in 2 of 4 cells" in _text(grid, {side: 1.0}, 1.002 * metres, **mesh)


def test_a_small_share_of_fast_cells_is_silent():
    """1000 cells of 1 m, each with sides of its own."""
    n = 1000
    few = int(LONG_STEP_SHARE * n)
    sides = dataclasses.replace(
        _block(), cell_sides=np.arange(4 * n, dtype=np.int32).reshape(n, 4),
        cell_side_sign=np.ones((n, 4), np.int8), side_width=np.ones(4 * n), cell_area=np.ones(n),
        cell_levels=np.ones(n, np.int32), n_wet=n, closed_sides=np.zeros(4 * n, bool))
    assert _text(sides, {4 * e: 5.0 for e in range(few)}, 1.0) is None
    assert f"in {few + 1} of 1000 cells" in _text(sides, {4 * e: 5.0 for e in range(few + 1)}, 1.0)


def test_the_steps_it_names():
    """Every cell crossed three times in 900 s: a tenth of a cell takes 30 s, a third 100 s."""
    grid = _block(**SIZES)
    speeds = {side: 0.01 for side in UPRIGHT}
    text = _text(grid, speeds, 900.0)
    assert text.startswith("numerics.dt: 900 s is long") and "up to 3.0 cells" in text
    assert "a step of 30 to 100 s" in text and "temporal_interp" not in text
    assert text.endswith("99% of the cells")
    assert _text(grid, speeds, 900.0, temporal_interp=False).endswith(
        "it needs numerics.temporal_interp: true")


# ---------------------------------------------------------------------------
# kelp run and kelp info
# ---------------------------------------------------------------------------

def _case(folder, *, three_d=True, dt=3600.0, speed=5.0):
    """A closed box of cells of 0.1 degrees with hourly records."""
    gt, mm = _write_case(folder, np.full((NY, NX), K), np.full((NY, NX), DZ),
                         np.full((K, NY, NX), speed), np.zeros((K, NY, NX)), n_time=4)
    (folder / "seeds.dat").write_text(f"{1.5 * D} {2.5 * D} 5.0\n")
    path = folder / "run.yaml"
    path.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d},
        "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
        "mesh": {"type": "nemo", "meshpath": mm, "nemo_grid": "cgrid"},
        "data": {"ncinput": gt, "inicloud": str(folder / "seeds.dat"),
                 "output_path": str(folder / "out.nc"), "time_averaging": "instant"},
        "time": {"start_time_idx": 0, "n_steps": 3}}))
    return path


def _long(texts):
    return [t.removeprefix("warning: ") for t in texts if "is long for this grid" in t]


@pytest.mark.parametrize("three_d", [True, False])
def test_run_and_info_give_the_same_warning(tmp_path, monkeypatch, three_d):
    read = []
    reader = readers.get_reader("nemo")
    real = reader.read_velocities
    monkeypatch.setattr(reader, "read_velocities", staticmethod(
        lambda ds, i, *a, **k: read.append(i) or real(ds, i, *a, **k)))
    path = _case(tmp_path, three_d=three_d)
    info = kelp("info", path)
    said, = _long(info.err.splitlines())
    assert info.code == 0 and read == [0]
    read.clear()
    ran = kelp("run", path)
    assert ran.code == 0 and _long(ran.warned) == [said]
    assert read == [0, 1, 2, 3]                             # no record a second time
    n = (NY - 1) * (NX - 1) * (K if three_d else 1)
    assert f"in {n} of {n} cells" in said


def test_a_short_step_is_silent(tmp_path):
    path = _case(tmp_path, dt=600.0)
    assert not _long(kelp("info", path).err.splitlines()) and not _long(kelp("run", path).warned)


def test_a_continued_run_does_not_repeat_it(tmp_path):
    path = _case(tmp_path)
    first = kelp("run", path, "--resume", "--stop-every", "1")
    assert first.code == 75 and len(_long(first.warned)) == 1
    assert not _long(kelp("info", path, "--resume").err.splitlines())
    ran = kelp("run", path, "--resume")
    assert ran.code == 0 and not _long(ran.warned)
