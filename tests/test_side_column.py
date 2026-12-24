"""Averages over the draft of an iceberg on cells with the velocity on their sides.

The main cases are NEMO files written here: 17 x 17 points of 0.5 degrees around (50 W, 65 S),
layers with interfaces at 0, 10, 25, 50, 100, 200 and 400 m, partial bottom cells, a ring of land.
The expected numbers come from the arrays that went into the files: on a regular grid the velocity
at a point is linear between the two sides of its cell, each speed times the thickness of the side
over that of the cell, and times the width of the side over that of the cell at the point.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from kelp.core.config import MeshConfig, ModeConfig
from kelp.core.mesh import build_search
from kelp.core.particles import make_state
from kelp.numerics.column_mean import column_scalar_mean, column_table, column_top_uv, column_uv
from kelp.numerics.integrators import euler_step
from kelp.numerics.side_velocity import side_step_3d
from kelp.readers import get_reader
from kelp.readers.nemo._mesh import build_nemo_cgrid_mesh
from tests import _side_reader
from tests import test_side_reader_contract as contract
from tests._bitwise import assert_bitwise
from tests._nemo_cgrid_orca import canon_layout
from tests.test_nemo_cgrid import _field, _orca_fields
from tests.test_side_diffusion import _mesh as _tiles

ZW = np.array([0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0])
N, STEP = 17, 0.5
WEST, SOUTH = -50.0 - 0.5 * N * STEP, -65.0 - 0.5 * N * STEP     # the corners of the first points
M = 111120.0
BEDS = (8.0, 22.0, 47.0, 90.0, 130.0, 200.0, 260.0, 400.0)


def _case(folder, *, bed, u, v, temp=0.0):
    """The files of one ocean and what the reader makes of them.  ``bed`` ``(N, N)`` in m, 0 =
    land; ``u``, ``v`` (at the east and north sides) and ``temp`` ``(records, K, N, N)``, or what
    broadcasts to it.  The namespace holds the arrays of the files, the mesh, the three records
    ``speeds`` of the sides and ``temps`` of the cells."""
    zw, K = ZW, ZW.size - 1
    k = np.arange(K)[:, None, None]
    bed = np.array(np.broadcast_to(bed, (N, N)), float)
    bed[[0, -1]] = bed[:, [0, -1]] = 0.0
    lev = np.searchsorted(zw, bed)                                # the layers that begin above it
    lev = np.where(bed > 0, lev, 0)
    e3t = np.where(k == lev - 1, bed - zw[np.maximum(lev - 1, 0)], np.diff(zw)[:, None, None])
    e3u, e3v, lu, lv = e3t.copy(), e3t.copy(), lev.copy(), lev.copy()
    for of_side, of_cell in ((e3u, e3t), (lu, lev)):
        of_side[..., :-1] = np.minimum(of_cell[..., :-1], of_cell[..., 1:])
    for of_side, of_cell in ((e3v, e3t), (lv, lev)):
        of_side[..., :-1, :] = np.minimum(of_cell[..., :-1, :], of_cell[..., 1:, :])
    j, i = np.mgrid[0:N, 0:N]
    lon, lat = WEST + (i + 0.5) * STEP, SOUTH + (j + 0.5) * STEP
    e1v = STEP * M * np.cos(np.deg2rad(lat + 0.5 * STEP))
    flat = {"nav_lon": lon, "nav_lat": lat, "glamf": lon + 0.5 * STEP, "gphif": lat + 0.5 * STEP,
            "e2u": np.full((N, N), STEP * M), "e1v": e1v, "e2t": np.full((N, N), STEP * M),
            "e1t": STEP * M * np.cos(np.deg2rad(lat))}
    deep = {"tmask": (k < lev).astype(float), "e3t_0": e3t, "e3u_0": e3u, "e3v_0": e3v}
    xr.Dataset({**{n: (("y", "x"), a) for n, a in flat.items()},
                **{n: (("z", "y", "x"), a) for n, a in deep.items()},
                "e3t_1d": ("z", np.diff(zw))}).to_netcdf(folder / "mesh_mask.nc")
    out = SimpleNamespace(lev=lev, bed=bed, e3t=e3t, e3u=e3u, e3v=e3v, e1v=e1v, zw=zw)
    time = {"time_counter": pd.date_range("2020-01-01", periods=3, freq="D")}
    for name, a, wet, land in (("uo", u, lu, 0.0), ("vo", v, lv, 0.0), ("thetao", temp, lev, np.nan)):
        a = np.where(k < wet, np.broadcast_to(a, (3, K, N, N)), land)
        setattr(out, name, a)
        grid = {"uo": "U", "vo": "V", "thetao": "T"}[name]
        xr.Dataset({name: (("time_counter", f"depth{grid.lower()}", "y", "x"), a)},
                   coords=time).to_netcdf(folder / f"E_grid_{grid}.nc")
    reader = get_reader("nemo")
    out.mesh = reader.load_mesh(MeshConfig(type="nemo", meshpath=str(folder / "mesh_mask.nc"),
                                           options={"nemo_grid": "cgrid"}))
    build_search(out.mesh)
    mode = ModeConfig(Fdrift3D=True, sample_vars=["thetao"])
    ds = reader.open_dataset(str(folder / "E_grid_T.nc"), mode_cfg=mode)
    out.records = [reader.read_velocities(ds, r, out.mesh, mode_cfg=mode, sample_vars=["thetao"])
                   for r in range(3)]
    out.speeds = [r.u for r in out.records]
    out.temps = [r.scalars["thetao"] for r in out.records]
    return out


@pytest.fixture(scope="module")
def rough(tmp_path_factory):
    """Random speeds, temperatures and beds, land in an eighth of the cells."""
    rng = np.random.default_rng(1)
    bed = np.where(rng.random((N, N)) < 0.12, 0.0, rng.choice(BEDS, (N, N)))
    u, v, temp = rng.normal(0.0, 0.3, (3, 3, ZW.size - 1, N, N))
    return _case(tmp_path_factory.mktemp("rough"), bed=bed, u=u, v=v, temp=5.0 * temp)


def _points(n, seed=2):
    """Points in the ring of land and inside, and drafts of 2 to 420 m, 500 on interfaces."""
    rng = np.random.default_rng(seed)
    lon, lat = (a + rng.uniform(STEP, (N - 1) * STEP, n) for a in (WEST, SOUTH))
    depth = rng.uniform(2.0, 420.0, n)
    depth[:500] = rng.choice(ZW[1:], 500)
    return lon, lat, depth


def _six(speeds):
    """``u_a, v_a, u_b, v_b, u_t, v_t``; the layout has no ``v``."""
    none = np.empty(0)
    a, b, t = speeds
    return a, none, b, none, t, none


def _uv(case, lon, lat, depth, *, alpha0=0.0, alpha=0.0, **kw):
    n = np.size(depth)
    lon, lat = (np.broadcast_to(np.asarray(a, float), n).copy() for a in (lon, lat))
    return column_uv(case.mesh, column_table(case.mesh, "side", case.zw.size - 1), "side",
                     _six(case.speeds), alpha0, alpha, lon, lat, np.asarray(depth, float),
                     np.ones(n, bool), **kw)


def _cells(lon, lat):
    """The point (row, column) of the cell and the position in it, 0 to 1."""
    x, y = (lon - WEST) / STEP, (lat - SOUTH) / STEP
    j, i = np.floor(y).astype(int), np.floor(x).astype(int)
    return j, i, x - i, y - j


def _own_layers(case, lon, lat, weights):
    """``u``, ``v`` of every layer, ``(K, n)`` each, from the arrays of the files."""
    j, i, x, y = _cells(lon, lat)
    wide = STEP * M * np.cos(np.deg2rad(lat))
    u = np.tensordot(weights, case.uo, 1) * case.e3u
    v = np.tensordot(weights, case.vo, 1) * case.e3v * case.e1v
    e3 = case.e3t[:, j, i]
    return (((1 - x) * u[:, j, i - 1] + x * u[:, j, i]) / e3,
            ((1 - y) * v[:, j - 1, i] + y * v[:, j, i]) / (e3 * wide))


def _own_share(case, lon, lat, depth):
    """How much of ``[0, depth]`` lies in every layer of the cell (m), and its lowest layer."""
    j, i, *_ = _cells(lon, lat)
    top = case.zw[:-1, None]
    below = np.where(np.arange(case.zw.size - 1)[:, None] < case.lev[j, i], case.e3t[:, j, i], 0.0)
    return np.clip(depth - top, 0.0, below), case.lev[j, i] - 1


def test_against_the_files(rough):
    """The top layer, the mean and the layer at the keel at 4000 points, between three records.

    Mutants, each red: the thickness of a side over that of the cell left out; the reference
    thickness for the partial cell; the part below the floor left out; ``alpha0`` and ``alpha``
    exchanged."""
    lon, lat, depth = _points(4000)
    top = _own_layers(rough, lon, lat, (0.45, 0.15, 0.4))
    share, last = _own_share(rough, lon, lat, depth)
    keel = np.clip(np.searchsorted(ZW, depth) - 1, 0, np.maximum(last, 0))   # an interface: above it
    assert (last < 0).sum() > 100 and (depth > share.sum(axis=0) + 1.0).sum() > 1000
    for at_depth in (False, True):
        got = _uv(rough, lon, lat, depth, alpha0=0.25, alpha=0.4, at_depth=at_depth)
        for of_layer, first, anomaly in zip(top, got[:2], got[2:4]):
            of_layer = np.where(last < 0, 0.0, of_layer)
            want = (of_layer[keel, np.arange(4000)] if at_depth
                    else (share * of_layer).sum(axis=0) / depth)
            np.testing.assert_allclose(first, of_layer[0], rtol=0, atol=1e-12)
            np.testing.assert_allclose(first + anomaly, want, rtol=0, atol=1e-12)
            assert np.abs(anomaly).max() > 0.3
        assert (got[4][last >= 0] == 1.0).all()


def test_by_hand(tmp_path):
    """A bottom step at 50 W: 400 m of water in the west, 180 m in the east, 0.5 m/s to the east
    in all of it.  The side is 80 m thick in the layer from 100 to 200 m, the western cell 100 m, so
    a keel at 165.85 m feels ``(100 + 65.85 x 80 / 100) x 0.5 / 165.85 = 0.4603`` m/s beside the
    side in the west and 0.5 m/s in the east.

    Mutant: the thicknesses left out -> red (0.5 on both sides)."""
    lon = WEST + (np.arange(N) + 0.5) * STEP
    case = _case(tmp_path, bed=np.where(lon < -50.0 + 0.5 * STEP, 400.0, 180.0), u=0.5, v=0.0)
    edge = WEST + STEP * np.ceil((-50.0 - WEST) / STEP)
    assert case.lev[8, [8, 9]].tolist() == [6, 5]
    u, _, du, dv, _ = _uv(case, [edge - 1e-9, edge + 1e-9], -65.0, [165.85, 165.85])
    np.testing.assert_allclose(u, 0.5, rtol=0, atol=1e-12)
    np.testing.assert_allclose(u + du, [0.4603, 0.5], rtol=0, atol=1e-4)
    assert (dv == 0.0).all()


def test_uniform_column(tmp_path):
    """Over a flat bed with a partial cell nothing at all is left of a uniform column, down to the
    bed.  Mutant: the mean minus the top value in place of the sum of the differences -> red."""
    case = _case(tmp_path, bed=370.0, u=0.3, v=-0.1)
    lon, lat, depth = _points(2000)
    out = _uv(case, lon, lat, np.minimum(depth, 370.0), alpha0=0.3, alpha=0.6)
    assert_bitwise(out[2], np.zeros(2000))
    assert_bitwise(out[3], np.zeros(2000))
    assert np.abs(out[0]).max() == pytest.approx(0.3, abs=1e-12)


@pytest.mark.parametrize("name", ["uo", "vo"])
def test_no_flow_through_land(rough, name):
    """Beside a closed side the mean across it is 0; beside any other the transport through its
    open layers over the draft, the same from both cells, for a keel at an interface.

    Mutant: the thickness of a side over that of the cell left out -> red."""
    east = name == "uo"
    j, i = np.nonzero(rough.lev[1:-2, 1:-2])                # wet, and the next cell has points
    j, i = j + 1, i + 1
    other = rough.lev[j, i + 1] if east else rough.lev[j + 1, i]
    e3, speed = (rough.e3u if east else rough.e3v)[:, j, i], getattr(rough, name)[0][:, j, i]
    lon, lat = WEST + (i + (1.0 if east else 0.5)) * STEP, SOUTH + (j + (0.5 if east else 1.0)) * STEP
    step = np.array([1e-9, 0.0]) if east else np.array([0.0, 1e-9])
    closed, stair = other == 0, (other > 0) & (other != rough.lev[j, i])
    assert closed.sum() > 15 and stair.sum() > 100
    for keel in ZW[3:]:
        open_ = np.clip(keel - ZW[:-1, None], 0.0, e3) * speed        # speed 0 where it is closed
        want = open_.sum(axis=0) / keel
        for side, use in ((-1.0, np.ones(j.size, bool)), (1.0, ~closed)):
            out = _uv(rough, (lon + side * step[0])[use], (lat + side * step[1])[use],
                      np.full(use.sum(), keel))
            got = out[0] + out[2] if east else out[1] + out[3]
            np.testing.assert_allclose(got, want[use], rtol=0, atol=1e-8)
        assert np.abs(want[closed]).max() == 0.0


def _same_top(mesh, vel, want, lon, lat):
    """The top layer of the record ``vel`` is ``want.u``, ``want.v``, whichever of the three
    records it is, the others missing."""
    gone, sel = np.full_like(vel.u, np.nan), np.ones(lon.size, bool)
    for alpha0, alpha, records in ((0.0, 0.0, (vel.u, gone, gone)), (0.3, 1.0, (gone, gone, vel.u))):
        got = column_top_uv(mesh, "side", _six(records), alpha0, alpha, lon, lat, sel)
        assert_bitwise(got[0], want.u)
        assert_bitwise(got[1], want.v)


def test_top_is_the_step(rough, tmp_path, monkeypatch):
    """The top layer is, bit for bit, the velocity a step begins with at the surface: in 3-D with
    the thicknesses, also where the whole ocean is one layer (uneven ground on the four tiles), in a
    2-D run on the same mesh without them.  It does not depend on the draft.

    Mutants, each red: a record of one layer read as a 2-D one; the thicknesses in a 2-D run."""
    lon, lat, depth = _points(500)
    inside = rough.lev[_cells(lon, lat)[:2]] > 0
    lon, lat, depth = lon[inside], lat[inside], depth[inside]
    want = side_step_3d(make_state(lon, lat), rough.records[0], rough.mesh, 60.0, 1.0, "euler", {})
    _same_top(rough.mesh, rough.records[0], want, lon, lat)
    assert_bitwise(_uv(rough, lon, lat, depth)[0], want.u)

    rng = np.random.default_rng(4)
    mesh, vel, *_ = _tiles(tmp_path, monkeypatch, contract.Flow.noise(rng, 0.3), levels=1, dz=[10.0],
                           bottom=rng.uniform(3.0, 10.0, (2 * contract.N, 2 * contract.N)))
    lon, lat = rng.uniform(-0.9, 0.9, (2, 300)) * contract.N * contract.H
    deep = side_step_3d(make_state(lon, lat), vel, mesh, 60.0, 1.0, "euler", {})
    assert vel.u.shape[0] == 1
    _same_top(mesh, vel, deep, lon, lat)
    with xr.open_dataset(tmp_path / "data.nc") as ds:
        vel = _side_reader.SideReader.read_velocities(ds, 0, mesh, ModeConfig())
    flat = euler_step(make_state(lon, lat), vel, mesh, 60.0, 1.0, 0, uv_interp="side")
    assert vel.u.ndim == 1 and np.abs(flat.u - deep.u).max() > 0.01
    _same_top(mesh, vel, flat, lon, lat)


def test_joints_of_the_tiles(tmp_path):
    """A flow of (0.4, -0.3) m/s at the surface that weakens downward, over four tiles whose axes
    point in four directions and whose sides have uneven widths: the same mean on all of them.

    Mutant: a sign of ``cell_side_sign`` dropped -> red."""
    profile = np.array([1.0, 0.5, 0.2, 0.1])
    contract._write(tmp_path, contract.Flow.uniform(0.4, -0.3), three_d=True, flat=True,
                    profile=profile)                            # layers of 10, 20, 30 and 24 m
    mesh = _side_reader.SideReader.load_mesh(MeshConfig(meshpath=str(tmp_path / "grid.nc")))
    with xr.open_dataset(tmp_path / "data.nc") as ds:
        vel = _side_reader.SideReader.read_velocities(ds, 0, mesh, ModeConfig(Fdrift3D=True))
    rng = np.random.default_rng(5)
    lon, lat = rng.uniform(-10.0, 10.0, (2, 400)) * contract.H
    near = rng.random(400) < 0.5
    lon[near] *= 0.02                                           # beside the joints
    case = SimpleNamespace(mesh=mesh, speeds=[vel.u] * 3, zw=contract.ZW)
    for depth, mean in ((8.0, 1.0), (45.0, (10 + 0.5 * 20 + 0.2 * 15) / 45),
                        (100.0, (10 + 0.5 * 20 + 0.2 * 30 + 0.1 * 24) / 100)):
        u, v, du, dv, _ = _uv(case, lon, lat, np.full(400, depth))
        np.testing.assert_allclose(u + du, 0.4 * mean, rtol=5e-4)
        np.testing.assert_allclose(v + dv, -0.3 * mean, rtol=5e-4)


@pytest.mark.parametrize("fold", ["T", "F"])
def test_over_the_fold(fold):
    """0.5 m/s to the north at the surface, half of it below 10 m, on a tripolar grid around the
    pole of the two folds: the same mean on both sides of the seam and of the fold.

    Mutant: a sign of ``cell_side_sign`` dropped -> red."""
    _, flon, flat, tmask, e2u, e1v, u, v = _orca_fields(fold, True)
    zw = np.array([0.0, 10.0, 40.0])
    mesh = build_nemo_cgrid_mesh(flon, flat, tmask, layout=canon_layout(fold), e2u=e2u, e1v=e1v,
                                 nlev2d=2 * tmask.astype(int), zw=zw, area=e2u * e1v)
    build_search(mesh)
    vel = _field(mesh, np.stack([u, 0.5 * u]), np.stack([v, 0.5 * v]))
    j = mesh.reader_data.cells[:mesh.sides.n_wet] // mesh.reader_data.layout.shape[1]
    # away from the pivots, whose sides are closed
    open_ = ~mesh.sides.closed_sides[mesh.sides.cell_sides[:mesh.sides.n_wet]].any(axis=1)
    assert (open_ & (j >= j.max() - 1)).sum() > 10
    lon, lat = mesh.elem_center_lon[:open_.size][open_], mesh.elem_center_lat[:open_.size][open_]
    case = SimpleNamespace(mesh=mesh, speeds=[vel.u] * 3, zw=zw)
    u, v, du, dv, _ = _uv(case, lon, lat, np.full(lon.size, 40.0))
    np.testing.assert_allclose(v + dv, 0.5 * (10 + 0.5 * 30) / 40, rtol=2e-3)
    np.testing.assert_allclose(u + du, 0.0, rtol=0, atol=1e-3)


@pytest.mark.parametrize("params", [None, (0.1, 0.02)])
def test_scalars(rough, params):
    """The temperature of the cell in every layer, that of the lowest wet layer below the floor,
    and of a quadratic cut at zero.  Nothing is read below the floor, where there is no number
    (NaN), and a dry cell has no value, also where a number stands there.  ``method`` does not
    matter.

    Mutant: a dry cell (``last`` -1) read as the last layer -> red."""
    lon, lat, depth = _points(4000, seed=6)
    share, last = _own_share(rough, lon, lat, depth)
    j, i, *_ = _cells(lon, lat)
    x = np.tensordot((0.75, 0.25), rough.thetao[:2], 1)[:, j, i] - 0.5
    if params is not None:
        x = np.maximum(params[0] * x + params[1] * x * x, 0.0)
    wet = last >= 0
    held = np.where(wet, x[last, np.arange(4000)], 0.0) * (depth - share.sum(axis=0))
    want = np.where(wet, (np.nansum(share * np.nan_to_num(x), axis=0) + held) / depth, 0.0)
    assert (~wet).sum() > 100 and np.isnan(rough.temps[0]).any()
    for fields in (rough.temps[:2], [np.nan_to_num(t, nan=9.0) for t in rough.temps[:2]]):
        value, ok = column_scalar_mean(
            rough.mesh, column_table(rough.mesh, "node", 6), *fields, 0.25, lon, lat, depth,
            np.ones(4000, bool), method="leastsq", params=params, offset=0.5)
        np.testing.assert_array_equal(ok, wet)
        np.testing.assert_allclose(value, want, rtol=0, atol=2e-15)


def test_no_value(rough):
    """0 with ``ok`` 0 outside every cell and for a particle not asked for; in a dry cell the
    current is 0 with ``ok`` 1.  A draft of 0 has the top layer alone."""
    j, i = np.argwhere(rough.lev[2:-2, 2:-2] == 0)[0] + 2
    wet = np.argwhere(rough.lev > 2)[0]
    centre = lambda j, i: (WEST + (i + 0.5) * STEP, SOUTH + (j + 0.5) * STEP)
    lon, lat = np.array([centre(j, i), (-70.0, -65.0), centre(*wet), centre(*wet)]).T
    depth, sel = np.array([90.0, 90.0, 90.0, 0.0]), np.array([True, True, False, True])
    table = column_table(rough.mesh, "side", 6)
    out = np.array(column_uv(rough.mesh, table, "side", _six(rough.speeds), 0.0, 0.0, lon, lat,
                             depth, sel))
    assert out[4].tolist() == [1.0, 0.0, 0.0, 1.0]
    assert (out[:4, :3] == 0.0).all() and (out[:2, 3] != 0.0).all() and (out[2:4, 3] == 0.0).all()
    value, ok = column_scalar_mean(rough.mesh, table, *rough.temps[:2], 0.0, lon, lat, depth, sel,
                                   method="nearest")
    assert ok.tolist() == [0.0, 0.0, 0.0, 1.0] and (value[:3] == 0.0).all()
    assert value[3] == rough.thetao[0][(0, *wet)]


def test_threads(rough):
    """One and eight threads: the same bytes."""
    numba = pytest.importorskip("numba")
    lon, lat, depth = _points(3000, seed=7)
    table = column_table(rough.mesh, "side", 6)

    def evaluate():
        return (*_uv(rough, lon, lat, depth, alpha0=0.3, alpha=0.6),
                *column_scalar_mean(rough.mesh, table, *rough.temps[:2], 0.4, lon, lat, depth,
                                    np.ones(3000, bool), method="nearest", params=(0.1, 0.2)))
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = evaluate()
        numba.set_num_threads(min(8, numba.config.NUMBA_NUM_THREADS))
        many = evaluate()
    finally:
        numba.set_num_threads(threads)
    for a, b in zip(one, many):
        assert_bitwise(a, b)
