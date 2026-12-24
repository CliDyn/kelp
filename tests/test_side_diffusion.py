"""Diffusion of the 3-D step on meshes with velocities on the cell sides (``mesh.sides``):
the horizontal kick ``Kh`` and the vertical kick ``A_z``.

Both kicks work in the wet column of the cell that contains the particle.  A horizontal kick
that would end on land or below the bed of its end cell is not done; the vertical kick folds at
the surface and at the bed.  So a cloud that fills the water uniformly keeps doing so, which is
the main check here; the others compare single kicks with the formulas, draw for draw.  The
meshes are lattices of the small reader of ``tests/_side_reader.py`` with a sea floor given in
each test.
"""
import dataclasses
import math
import warnings

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp.cli.main import main as kelp
from kelp.core.config import AppConfig, DiffusionConfig, MeshConfig, ModeConfig, NumericsConfig
from kelp.core.geometry import METERS_PER_DEG_LAT, RAD2DEG, great_circle_distance
from kelp.core.io import VelocityField
from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.numerics import integrators
from kelp.numerics.az_substeps import az_columns
from kelp.numerics.diffusion import (COMP_VERTICAL, DiffusionStepArgs, _fill_uniform_kicks,
                                     _loop_az_kick_zlevel, _standard_normal,
                                     az_column_value_gradient, reflect_depth,
                                     sphere_displace_arrays)
from kelp.numerics.integrators import euler_step, rk2_step, rk4_step
from kelp.numerics.side_velocity import BED_GAP
from kelp.readers._sides import az_at_interfaces
from kelp.readers.mitgcm._grid import build_mesh, load_grid
from kelp.readers.nemo._mesh import build_nemo_cgrid_mesh
from kelp.side_checks import kick_length_warning
from kelp.tracking import _step_mobile
from tests import _mitgcm_files, _side_reader, test_nemo_cgrid3d
from tests import test_side_reader_contract as contract
from tests.test_nemo_cgrid import _grid
from tests.test_side_modules import _case
from tests.test_side_reader_contract import two_names  # noqa: F401  (registers the reader)

N, H, M = contract.N, contract.H, contract.M
ALIVE, OUTSIDE = int(ParticleStatus.ALIVE), int(ParticleStatus.OUTSIDE)
SURFACED = int(ParticleStatus.SURFACED)
REST = contract.Flow.uniform(0.0, 0.0)
MIXING = ModeConfig(Fdrift2D=False, Fdrift3D=True)


# ---------------------------------------------------------------------------
# meshes, clouds and single steps
# ---------------------------------------------------------------------------

def _mesh(folder, monkeypatch, flow=REST, *, levels=None, bottom, dz=contract.DZ, **kw):
    """``(mesh, field, levels, floors)``; levels and floors on the lattice, ``[x + N, y + N]``."""
    lev, floor = _case(folder, monkeypatch, flow, levels=levels, bottom=bottom, dz=dz, **kw)
    mesh = _side_reader.SideReader.load_mesh(MeshConfig(meshpath=str(folder / "grid.nc")))
    with xr.open_dataset(folder / "data.nc") as ds:
        vel = _side_reader.SideReader.read_velocities(ds, 0, mesh, MIXING)
    return mesh, vel, lev, np.where(lev > 0, floor, 0.0)


def _basin(rng, dz, low, high):
    """20 x 20 wet cells with ``low`` to ``high`` levels, dry all round and three dry cells
    inside; the lowest layer is 0.3 to 0.9 of its reference."""
    lev = np.zeros((2 * N, 2 * N), dtype=int)
    wet = np.s_[N - 10:N + 10, N - 10:N + 10]
    lev[wet] = rng.integers(low, high + 1, (20, 20))
    lev[[N - 5, N, N + 6], [N + 4, N, N - 7]] = 0
    return lev, (0.3 + 0.6 * rng.random(lev.shape)) * np.asarray(dz)[np.maximum(lev, 1) - 1]


def _where(state):
    """Lattice indices of the particles' cells, from the positions alone."""
    return tuple(np.floor(p / H).astype(int) + N for p in (state.lon, state.lat))


def _cloud(rng, floor, n):
    """``n`` particles uniform in the volume of the basin, from the surface to the bed."""
    lon, lat, z = [], [], []
    edge = 10.0 * H
    while sum(map(len, lon)) < n:
        x = rng.uniform(-edge, edge, n)
        y = np.rad2deg(np.arcsin(rng.uniform(-1, 1, n) * np.sin(np.deg2rad(edge))))
        d = rng.uniform(0.0, floor.max(), n)
        ok = d < floor[tuple(np.floor(p / H).astype(int) + N for p in (x, y))] - BED_GAP
        for out, a in zip((lon, lat, z), (x, y, d)):
            out.append(a[ok])
    return make_state(*(np.concatenate(a)[:n] for a in (lon, lat, z)))


def _layers(state, lev, floor, zw):
    """Counts and expected shares per (cell, layer) of the wet cells: volumes on the sphere, the
    lowest layer down to the bed."""
    K = len(zw) - 1
    i, j = _where(state)
    k = np.minimum(np.searchsorted(zw, state.z, side="right") - 1, lev[i, j] - 1)
    assert (lev[i, j] > 0).all() and (state.z >= 0).all()
    assert (state.z <= floor[i, j] - BED_GAP).all()
    count = np.zeros(lev.shape + (K,))
    np.add.at(count, (i, j, k), 1)
    edge = np.sin(np.deg2rad(H * np.arange(-N, N + 1)))
    layer = np.arange(K)
    dz = np.where(layer < lev[..., None] - 1, np.diff(zw),
                  np.where(layer == lev[..., None] - 1, floor[..., None] - BED_GAP - zw[:-1], 0.0))
    volume = dz * np.diff(edge)[None, :, None]
    return count, volume / volume.sum()


def _chi2(count, share):
    """Chi-square per degree of freedom over the bins that expect more than 5 particles."""
    want = share * count.sum()
    use = want > 5
    return float((((count - want) ** 2)[use] / want[use]).sum() / (use.sum() - 1))


def _args(kh=0.0, step_i=0, **kw):
    return DiffusionStepArgs("uniform", kh, kh, 0, 0, step_i, **kw)


def _steps(state, vel, mesh, dt, n, step=euler_step, time_dir=1.0, **kw):
    for g in range(n):
        state = step(state, vel, mesh, dt, time_dir, diffusion=_args(step_i=g, **kw))
    return state


def _draws(state, kh, dt, *, step_i=0, pid_offset=0):
    """The end points of the horizontal kicks of all particles, from their draws."""
    P = state.n_particles
    everyone = np.ones(P, dtype=bool)
    dx, dy = _fill_uniform_kicks(kh, kh, dt, np.uint64(0), np.uint64(0), np.uint64(step_i),
                                 everyone, P, np.uint64(pid_offset))
    return sphere_displace_arrays(state.lon, state.lat, dx, dy, everyone)


def _exact(lon):
    """Longitudes that the step's own wrap into [-180, 180) does not round."""
    return np.round(lon * 2.0 ** 20) / 2.0 ** 20


def _same(a, b, names=("lon", "lat", "z", "status", "nearest_node")):
    for name in names:
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)


# ---------------------------------------------------------------------------
# the horizontal kick
# ---------------------------------------------------------------------------

def test_a_uniform_cloud_stays_uniform_under_kh(tmp_path, monkeypatch):
    """A closed basin with 1 to 4 layers and partial bottom cells, 60 kicks of 850 m: the cloud
    stays uniform over (cell, layer).
    Mutants, each red: the particle put on the bed of a shallower cell instead of no kick; a
    kick into land counted as a loss; the bed from ``mesh.depth`` at the nearest node."""
    rng = np.random.default_rng(3)
    lev, bottom = _basin(rng, contract.DZ, 1, 4)
    mesh, vel, lev, floor = _mesh(tmp_path, monkeypatch, levels=lev, bottom=bottom)
    np.maximum.at(mesh.depth, mesh.elem_nodes, mesh.sides.az_columns[1][:, None])   # not to be used
    start = _cloud(rng, floor, 100_000)
    end = _steps(start, vel, mesh, 3600.0, 60, kh=100.0)
    assert (end.status == ALIVE).all()
    count, share = _layers(end, lev, floor, contract.ZW)
    assert (share * 1e5 > 5).sum() > 900
    assert 0.85 < _chi2(count, share) < 1.15
    assert np.abs(end.lon - start.lon).mean() > 0.5 * H                 # they did move


def test_a_rejected_kick_keeps_the_end_of_the_flow(tmp_path, monkeypatch):
    """Where a kick would end on land or under the bed, the particle has the position and the
    node of the run without diffusion, and its depth, not under the bed; the others are where
    their draw puts them.  Mutant: a rejected particle back at the start of the step -> red."""
    rng = np.random.default_rng(4)
    lev = rng.integers(1, 5, (2 * N, 2 * N))
    lev[rng.random(lev.shape) < 0.1] = 0
    bottom = (0.3 + 0.6 * rng.random(lev.shape)) * contract.DZ[np.maximum(lev, 1) - 1]
    mesh, vel, lev, floor = _mesh(tmp_path, monkeypatch, contract.Flow.uniform(0.3, 0.1),
                                  levels=lev, bottom=bottom)
    start = _cloud(rng, floor, 2000)
    flow = euler_step(start, vel, mesh, 3600.0, 1.0)
    columns, kick = [], integrators._apply_split_az_kick
    monkeypatch.setattr(integrators, "_apply_split_az_kick",
                        lambda *a, **kw: columns.append(kw["column"]) or kick(*a, **kw))
    end = euler_step(start, vel, mesh, 3600.0, 1.0, diffusion=_args(kh=100.0))
    assert (flow.status == ALIVE).all() and (end.status == ALIVE).all()

    here = _where(flow)
    wet = lev[here] > 0
    z = np.where(wet, np.minimum(flow.z, floor[here] - BED_GAP), flow.z)
    lon, lat = _draws(flow, 100.0, 3600.0)
    there = _where(make_state(lon, lat))
    done = wet & (lev[there] > 0) & (z <= floor[there] - BED_GAP)
    assert (wet & ~done).sum() >= 50 and done.sum() >= 50
    assert (flow.lon != start.lon).sum() > 1500
    np.testing.assert_array_equal(end.lon, np.where(done, lon, flow.lon))
    np.testing.assert_array_equal(end.lat, np.where(done, lat, flow.lat))
    np.testing.assert_array_equal(end.z, z)
    nn = find_nearest_nodes(mesh, end.lon, end.lat)
    np.testing.assert_array_equal(end.nearest_node, nn)
    cell, _ = find_containing_elements(mesh, end.lon, end.lat, nn)
    np.testing.assert_array_equal(columns[0].cell[wet], cell[wet])
    np.testing.assert_array_equal(columns[0].bed[wet], floor[_where(end)][wet] - BED_GAP)


def test_the_end_point_is_put_on_the_bed_first(tmp_path, monkeypatch):
    """The flow carries a particle past a closed side, at 55 m into a cell with the floor at
    22 m, and a seed lies at 30 m there: a step with a kick puts both on the bed, one without
    diffusion leaves them.  Mutant: no projection -> red."""
    lev, bottom = np.full((2 * N, 2 * N), 4), np.full((2 * N, 2 * N), 40.0)
    lev[N + 1:], bottom[N + 1:] = 2, 12.0
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, contract.Flow.uniform(0.3, 0.0), levels=lev,
                          bottom=bottom, profile=[1, 1, 1, 0])
    start = make_state([0.9 * H, 5.5 * H], [0.5 * H, 0.5 * H], [58.0, 30.0])
    flow = euler_step(start, vel, mesh, 20_000.0, 1.0)
    assert (flow.lon[0] > H) and (flow.status == ALIVE).all()
    np.testing.assert_allclose(flow.z, [55.0, 30.0], atol=0.5)
    end = euler_step(start, vel, mesh, 20_000.0, 1.0, diffusion=_args(kh=1e-9))
    np.testing.assert_allclose(end.z, 21.999, rtol=1e-14)
    np.testing.assert_allclose(end.lon, flow.lon, atol=1e-6)


def test_a_surfaced_particle_is_kicked_at_the_surface(tmp_path, monkeypatch):
    """The downward flow at the surface takes the end point of the step to 5 m; next to the
    particles lie cells 1 m deep, on another side a dry cell.  SURFACED particles are judged at
    the surface and get into the shallow cells; ALIVE ones with the same draws do not.  A kick
    onto land is not done for either.
    Mutants, each red: the mask not used in ``apply_side_kicks``; not handed over by
    ``_step_mobile``."""
    lev, bottom = np.full((2 * N, 2 * N), 4), np.full((2 * N, 2 * N), 40.0)
    lev[N], bottom[N] = 1, 1.0
    lev[N + 1:] = 0
    lev[N - 1, N - 1] = 0
    mesh, vel, lev, _ = _mesh(tmp_path, monkeypatch, contract.Flow.spreading(1e-4), levels=lev,
                              bottom=bottom)
    P, near = 400, 300.0 / 111120.0
    start = make_state(np.full(P, -near), np.full(P, near), np.zeros(P))
    flow = euler_step(start, vel, mesh, 600.0, 1.0)
    assert (flow.z > 2.0).all()
    lon, lat = _draws(flow, 100.0, 600.0)
    levels = lev[_where(make_state(lon, lat))]
    shallow, dry = levels == 1, levels == 0
    assert shallow.sum() >= 20 and dry.sum() >= 20
    for status in (SURFACED, ALIVE):
        state = start.replace(status=np.full(P, status, dtype=np.int32))
        end = _step_mobile(euler_step, state, vel, mesh, 600.0, 1.0, diffusion=_args(kh=100.0))
        done = ~dry if status == SURFACED else ~dry & ~shallow
        assert (end.status == status).all()
        np.testing.assert_array_equal(end.lon, np.where(done, lon, flow.lon))
        np.testing.assert_array_equal(end.lat, np.where(done, lat, flow.lat))
        np.testing.assert_array_equal(end.z, np.zeros(P) if status == SURFACED else flow.z)


#: from a run of the version before ``DiffusionStepArgs.surfaced``
LON_BEFORE = [5.0558949445195935, 5.048301535065349, 5.048627065136799, 5.05]
LAT_BEFORE = [4.94892641216646, 4.9499885648107975, 4.952961045293817, 4.95]
Z_BEFORE = [0.0, 0.0, 15.494159496514982, 0.0]


def test_step_mobile_leaves_other_meshes_alone():
    """On a node mesh the mask of the SURFACED particles changes nothing: the numbers of the
    version before it, and the same bytes as without the mask."""
    from tests import _column_mesh as cm
    mesh = cm.column_mesh([0.0, 10.0, 20.0, 50.0])
    E, K = mesh.n_elements, 4
    vel = VelocityField(u=np.full((K - 1, E), 0.1), v=np.full((K - 1, E), 0.05),
                        eta=np.zeros(mesh.n_nodes), w=np.full((K, mesh.n_nodes), 1e-3))
    state = make_state(np.full(4, 5.05), np.full(4, 4.95), [0.0, 0.0, 12.0, 0.0])
    state = state.replace(status=np.array([SURFACED, SURFACED, ALIVE, OUTSIDE], dtype=np.int32))
    diffusion = _args(kh=100.0, step_i=3, az_enabled=True, az_const=1e-2)
    end = _step_mobile(euler_step, state, vel, mesh, 600.0, 1.0, diffusion=diffusion)
    np.testing.assert_allclose(end.lon, LON_BEFORE, rtol=1e-14)
    np.testing.assert_allclose(end.lat, LAT_BEFORE, rtol=1e-14)
    np.testing.assert_allclose(end.z, Z_BEFORE, rtol=1e-13)
    assert end.status.tolist() == [SURFACED, SURFACED, ALIVE, OUTSIDE]
    shown = state.replace(status=np.array([ALIVE, ALIVE, ALIVE, OUTSIDE], dtype=np.int32))
    plain = euler_step(shown, vel, mesh, 600.0, 1.0, diffusion=diffusion)
    _same(end, plain.replace(z=np.where(state.status == SURFACED, 0.0, plain.z),
                             status=state.status))


def test_on_land_nothing_is_drawn(tmp_path, monkeypatch):
    """A particle in a dry cell keeps its bits through ten kicks; one whose kick leaves the mesh
    through an open edge ends there, at the position where the step began, not where the flow
    had brought it; no other particle is lost."""
    lev = np.full((2 * N, 2 * N), 4)
    lev[10:20, 10:20] = 0
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, contract.Flow.uniform(0.02, 0.0), levels=lev,
                          bottom=40.0)
    land = make_state(_exact(np.linspace(-13.7, -4.3, 40) * H), np.linspace(-13.4, -4.6, 40) * H,
                      np.linspace(0.0, 30.0, 40))
    _same(_steps(land, vel, mesh, 600.0, 10, kh=100.0, az_enabled=True, az_const=1e-2), land,
          ("lon", "lat", "z", "status"))

    P = 200
    edge = make_state(_exact(np.full(P, 23.95 * H)), np.full(P, 0.5 * H), np.full(P, 20.0))
    edge = edge.replace(failure_reason=np.zeros(P, dtype=np.int8))
    flow = euler_step(edge, vel, mesh, 600.0, 1.0)
    end = _steps(edge, vel, mesh, 600.0, 1, kh=100.0)
    lon, lat = _draws(flow, 100.0, 600.0)
    out = lon > N * H
    assert 20 < out.sum() < 180 and (flow.lon > edge.lon).all()
    np.testing.assert_array_equal(end.status, np.where(out, OUTSIDE, ALIVE))
    np.testing.assert_array_equal(end.failure_reason,
                                  np.where(out, int(FailureReason.OUT_OF_BOUNDS), 0))
    np.testing.assert_array_equal(end.lon, np.where(out, edge.lon, lon))
    np.testing.assert_array_equal(end.lat, np.where(out, edge.lat, lat))
    np.testing.assert_array_equal(end.z, 20.0)


# ---------------------------------------------------------------------------
# the border of the raster: land there has no cells
# ---------------------------------------------------------------------------

def _nemo_mesh(levels=None):
    """The mesh of ``test_nemo_cgrid3d``, closed all round without ``levels``: rows 1 to 4 and
    columns 1 to 8 are wet, the land in row 0 and in column 0 has no cells in the mesh."""
    if levels is None:
        return test_nemo_cgrid3d._box()[0]
    ny, nx = levels.shape
    (lon, lat), _ = _grid(ny, nx)
    return build_nemo_cgrid_mesh(lon, lat, levels > 0, nlev2d=levels, zw=test_nemo_cgrid3d.ZW,
                                 area=np.full((ny, nx), 1.2e8))


def _mitgcm_mesh(folder):
    """11 x 9 wet cells; the land in the last row and column has none, on no side."""
    b = _mitgcm_files.box(0.0, 0.1, 12, 0.0, 1.0, 10)
    b.levels[:] = 4
    b.levels[-1] = b.levels[:, -1] = 0
    _mitgcm_files.write(folder, "xmitgcm", _mitgcm_files.uniform(0.0, 0.0), b)
    return build_mesh(load_grid(str(folder / "grid.nc")), "box")


def _at_rest(mesh):
    s = mesh.sides
    K = s.vertical.zw.size - 1
    return VelocityField(u=np.zeros((K, s.n_sides)), v=np.empty(0), eta=np.zeros(mesh.n_nodes),
                         w=np.zeros((K + 1, mesh.n_elements)), uv_layout="side")


def _rectangle(mesh):
    """West, east, south and north end of the wet cells."""
    q = mesh.elem_nodes[:mesh.sides.n_wet]
    return tuple(f(a[q]) for a in (mesh.nodes_lon, mesh.nodes_lat) for f in (np.min, np.max))


def _at_the_walls(mesh, P=100, metres=111.0):
    """``P`` particles along each of the four walls: west, east, south, north."""
    w, e, s, n = _rectangle(mesh)
    d = metres / METERS_PER_DEG_LAT
    x, y = (np.linspace(a + 0.1 * (b - a), b - 0.1 * (b - a), P) for a, b in ((w, e), (s, n)))
    one = np.ones(P)
    return make_state(_exact(np.concatenate([(w + d) * one, (e - d) * one, x, x])),
                      np.concatenate([y, y, (s + d) * one, (n - d) * one]), np.full(4 * P, 5.0))


@pytest.mark.parametrize("model", ["nemo", "mitgcm"])
def test_closed_box(tmp_path, model):
    """Kicks of 190 m, 8 of them, 111 m from each wall: a wall is a wall, also where the land
    behind it is the border of the raster and has no cells.
    Mutant: a kick out of the mesh from a cell at a closed side as a loss -> red."""
    mesh = _nemo_mesh() if model == "nemo" else _mitgcm_mesh(tmp_path)
    end = _steps(_at_the_walls(mesh), _at_rest(mesh), mesh, 900.0, 8, kh=20.0)
    lost = (end.status != ALIVE).reshape(4, -1).sum(axis=1)
    assert lost.tolist() == [0, 0, 0, 0]
    cell, inside = find_containing_elements(mesh, end.lon, end.lat, end.nearest_node)
    assert inside.all() and (cell < mesh.sides.n_wet).all()


def test_uniform_cloud_in_a_box_closed_by_the_raster():
    """60 kicks of 1700 m in cells of 11 km: nobody is lost, and the cloud stays uniform."""
    mesh, P = _nemo_mesh(), 40_000
    n, rng = mesh.sides.n_wet, np.random.default_rng(2)
    q = mesh.elem_nodes[:n]
    e = rng.integers(0, n, P)
    lon, lat = (a[q[e, 0]] + rng.random(P) * (a[q[e, 2]] - a[q[e, 0]])
                for a in (mesh.nodes_lon, mesh.nodes_lat))
    end = _steps(make_state(lon, lat, rng.uniform(0.0, 40.0, P)), _at_rest(mesh), mesh, 3600.0, 60,
                 kh=400.0)
    assert (end.status != ALIVE).sum() == 0
    cell, _ = find_containing_elements(mesh, end.lon, end.lat, end.nearest_node)
    count = np.bincount(cell, minlength=mesh.n_elements)[:n]
    assert _chi2(count, np.full(n, 1.0 / n)) < 1.5


def test_open_edges_still_lose():
    """A crop wet to its border, with land in the second row: a kick that ends beyond the edge
    loses the particle, the others stay, also from the cells of the first row beside the land.
    Mutants, each red: no regard to the open sides of the cell; the edge of the mesh as coast."""
    levels = np.full((6, 10), 5)
    levels[2, 4:6] = 0
    mesh = _nemo_mesh(levels)
    west, east, south, north = _rectangle(mesh)
    start = _at_the_walls(mesh)
    end = _steps(start, _at_rest(mesh), mesh, 900.0, 1, kh=20.0)
    lon, lat = _draws(start, 20.0, 900.0)
    out = (lon < west) | (lon > east) | (lat < south) | (lat > north)
    assert (out.reshape(4, -1).sum(axis=1) > 15).all()
    beside = (start.lat < south + 0.1) & (np.abs(start.lon - 0.4) < 0.1)
    assert (out & beside).sum() > 3
    np.testing.assert_array_equal(end.status, np.where(out, OUTSIDE, ALIVE))
    np.testing.assert_array_equal(end.lon, np.where(out, start.lon, lon))


def test_same_draws_as_on_other_meshes(tmp_path, monkeypatch):
    """The great circle of the draws keyed by the slot, also in a shard of the release."""
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=40.0)
    rng = np.random.default_rng(6)
    whole = make_state(_exact(rng.uniform(-15, 15, 60) * H), rng.uniform(-15, 15, 60) * H,
                       np.full(60, 5.0))
    for first in (0, 7):
        part = make_state(whole.lon[first:], whole.lat[first:], whole.z[first:])
        end = euler_step(part, vel, mesh, 900.0, 1.0, diffusion=_args(kh=30.0, pid_offset=first))
        lon, lat = _draws(whole, 30.0, 900.0)
        np.testing.assert_array_equal(end.lon, lon[first:])
        np.testing.assert_array_equal(end.lat, lat[first:])
        np.testing.assert_array_equal(end.z, 5.0)


def test_variance_of_kh(tmp_path, monkeypatch):
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=40.0)
    start = make_state(np.full(20_000, 0.3 * H), np.full(20_000, 0.4 * H), np.full(20_000, 5.0))
    end = _steps(start, vel, mesh, 600.0, 100, kh=10.0)
    x = (end.lon - start.lon) * METERS_PER_DEG_LAT * np.cos(np.deg2rad(0.4 * H))
    y = (end.lat - start.lat) * METERS_PER_DEG_LAT
    np.testing.assert_allclose([x.var(), y.var()], 2.0 * 10.0 * 60_000.0, rtol=0.03)
    np.testing.assert_array_equal(end.z, 5.0)


def test_without_a_source_nothing_changes(tmp_path, monkeypatch):
    """Diffusion switched on with ``Kh`` = 0 and ``az_const`` = 0: the bytes of the step without
    it, seeds below the floor included.  Mutant: the projection made without a source -> red."""
    rng = np.random.default_rng(8)
    lev, bottom = _basin(rng, contract.DZ, 1, 4)
    mesh, vel, lev, floor = _mesh(tmp_path, monkeypatch, contract.Flow.uniform(0.3, 0.1),
                                  levels=lev, bottom=bottom)
    start = _cloud(rng, floor, 500)
    start = start.replace(z=np.where(np.arange(500) < 50, start.z + 60.0, start.z))
    plain = euler_step(start, vel, mesh, 3600.0, 1.0)
    _same(euler_step(start, vel, mesh, 3600.0, 1.0,
                     diffusion=_args(az_enabled=True, az_const=0.0)), plain)
    assert (plain.z > floor[_where(plain)]).sum() >= 40


# ---------------------------------------------------------------------------
# the length of the horizontal kick
# ---------------------------------------------------------------------------

def _config(kh, *, three_d=True):
    return AppConfig(mode=ModeConfig(Fdrift2D=not three_d, Fdrift3D=three_d),
                     numerics=NumericsConfig(diffusion=DiffusionConfig(
                         enabled=True, kh_zonal=kh, kh_meridional=kh)))


def _shortest(mesh, cells):
    a = mesh.elem_nodes[cells]
    b = a[:, [1, 2, 3, 0]]
    return great_circle_distance(mesh.nodes_lon[a], mesh.nodes_lat[a], mesh.nodes_lon[b],
                                 mesh.nodes_lat[b], METERS_PER_DEG_LAT * RAD2DEG).min()


def test_the_warning_on_the_kick_length(tmp_path, monkeypatch):
    """From three standard deviations as long as the shortest side of the wet cells on; a narrow
    dry cell does not count, nor two corners on one point (a pole).
    Mutant: the shortest side of all cells -> red."""
    lev = np.full((2 * N, 2 * N), 4)
    lev[0] = 0
    mesh, *_ = _mesh(tmp_path, monkeypatch, levels=lev, bottom=40.0)
    (low, high), (one, two) = (
        [int(np.argmin(np.hypot(mesh.nodes_lon - x * H, mesh.nodes_lat - y * H))) for y in (5, 6)]
        for x in (-N, N))
    mesh.nodes_lat[high] = mesh.nodes_lat[low] + 0.1 * H        # one side of a dry cell
    n_wet = mesh.sides.n_wet
    L = _shortest(mesh, np.s_[:n_wet])
    assert _shortest(mesh, np.s_[n_wet:]) < 0.2 * L
    dt = L ** 2 / (18.0 * 50.0)
    assert kick_length_warning(_config(50.0), mesh, 0.999 * dt) is None
    for sign in (1, -1):
        text = kick_length_warning(_config(50.0), mesh, sign * 1.001 * dt)
        assert text == (
            f"the horizontal kick: three standard deviations of one kick (3 sqrt(2 Kh dt) = "
            f"{L * math.sqrt(1.001):.4g} m) exceed the shortest side of the wet cells ({L:.4g} m); "
            "only the end point of a kick is tested, so a kick may pass a wall one cell wide; "
            f"numerics.dt <= {math.floor(dt / 1000) * 1000:g} s satisfies the bound")
    mesh.nodes_lat[two] = mesh.nodes_lat[one]                   # wet cells on the other edge
    assert _shortest(mesh, np.s_[:n_wet]) < 1.0
    assert kick_length_warning(_config(50.0), mesh, 1.001 * dt) == text
    for config in (_config(0.0), _config(50.0, three_d=False), AppConfig(mode=MIXING)):
        assert kick_length_warning(config, mesh, 1e9) is None


def _mixing(**kw):
    return {"diffusion": {"enabled": True, "scheme": "uniform", **kw}}


def _kick_texts(texts):
    return [t for t in texts if "horizontal kick:" in t.lower()]


def test_run_and_info_say_the_length_of_the_kick(tmp_path, monkeypatch, capsys):
    """The run warns once for all its realizations; ``kelp info`` prints the same text, and
    without a step that it was not compared."""
    _case(tmp_path, monkeypatch, REST, bottom=40.0, amp=(1.0,))
    path = contract._yaml(tmp_path, "sidea", "long", [[0.5, 0.5, 5.0]], dt=86400, three_d=True,
                          numerics={"dt": 86400, "integrator": "euler", "temporal_interp": False,
                                    **_mixing(kh_zonal=50.0, kh_meridional=50.0)},
                          time={"start_date": None, "start_time_idx": 0, "n_steps": 1,
                                "num_runs": 2, "run_interval": 0})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert kelp(["run", str(path)]) == 0
    said = _kick_texts(str(w.message) for w in caught)
    assert len(said) == 1 and "numerics.dt <= 21000 s" in said[0], said
    capsys.readouterr()
    assert kelp(["info", str(path)]) == 0
    assert _kick_texts(capsys.readouterr().out.splitlines()) == ["  warning: " + said[0]]
    raw = yaml.safe_load(path.read_text())
    del raw["numerics"]["dt"]
    path.write_text(yaml.safe_dump(raw))
    assert kelp(["info", str(path)]) == 0
    assert _kick_texts(capsys.readouterr().out.splitlines()) == [
        "  Horizontal kick:   its length is not compared with the cells (needs numerics.dt)"]


# ---------------------------------------------------------------------------
# the vertical kick
# ---------------------------------------------------------------------------

def _az(mesh, tops):
    """The hand-over array of ``A_z`` at the tops of the layers, ``(K,)`` or ``(K, n_wet)``."""
    tops = np.asarray(tops, dtype=float)
    K, n_wet = mesh.sides.vertical.zw.size - 1, mesh.sides.n_wet
    return az_at_interfaces(np.broadcast_to(tops.reshape(K, -1), (K, n_wet)).copy(), mesh.sides,
                            "avt", "record 0")


def _with(vel, az):
    return dataclasses.replace(vel, az=az)


FIELD = {"az_enabled": True, "az_requires_field": True}


def _one_kick(z, value, slope, dt, slot, bed):
    """``(proposal, result)`` of one kick of the formula, with the draw of the slot."""
    xi = _standard_normal(np.uint64(0), np.uint64(0), np.uint64(slot), np.uint64(0),
                          np.uint64(COMP_VERTICAL))
    proposal = z + (slope * dt + math.sqrt(2.0 * value * dt) * xi)
    return proposal, reflect_depth(proposal, 0.0, bed)


def test_the_kick_reads_the_partial_cell(tmp_path, monkeypatch):
    """At 11 m over a floor at 12 m, ``A_z`` = 0.02 at 10 m: value and slope of the line to 0 at
    the floor, folded at 11.999 m, in the cell that holds the particle and not in the one whose
    number is that of the nearest node.
    Mutants, each red: the fold at the interface below the floor (slot 13 ends at 12.865);
    column or floor at the nearest node; no slope."""
    rng = np.random.default_rng(9)
    lev, bottom = np.ones((2 * N, 2 * N), dtype=int), rng.uniform(3.0, 9.0, (2 * N, 2 * N))
    lev[N - 4, N - 6], bottom[N - 4, N - 6] = 2, 2.0
    mesh, vel, lev, floor = _mesh(tmp_path, monkeypatch, levels=lev, bottom=bottom,
                                  dz=[10.0, 10.0, 10.0])
    P = 400
    start = make_state(_exact(np.full(P, -3.7 * H)), np.full(P, -5.6 * H), np.full(P, 11.0))
    nn = find_nearest_nodes(mesh, start.lon, start.lat)
    (cell,), _ = find_containing_elements(mesh, start.lon[:1], start.lat[:1], nn[:1])
    tops = rng.uniform(1e-3, 1e-1, (3, mesh.sides.n_wet))
    tops[:2, cell] = 0.02
    field = _az(mesh, tops)
    z, floors, _ = az_columns(mesh)
    assert z is mesh.sides.vertical.zw and floors[cell] == 12.0
    other = nn[0]
    assert other != cell and floors[other] < 9.0 and field[0, other] != 0.02
    value, slope = az_column_value_gradient(field, z, cell, 11.0, 12.0)
    np.testing.assert_allclose([value, slope], [0.01, -0.01], rtol=1e-14)
    end = _steps(start, _with(vel, field), mesh, 100.0, 1, **FIELD)
    want = np.array([_one_kick(11.0, value, slope, 100.0, i, 12.0 - BED_GAP) for i in range(P)])
    np.testing.assert_array_equal(end.z, want[:, 1])
    assert (want[:, 0] > 11.999).sum() >= 20
    np.testing.assert_allclose(want[13], [12.865326, 11.132674], atol=1e-6)
    _same(end, start, ("lon", "lat", "status"))


def _with_az(folder, tops):
    """``data.nc`` with a field ``avt`` at the tops of the layers, constant over the cells."""
    with xr.open_dataset(folder / "data.nc") as ds:
        ds = ds.load()
    shape = (ds.sizes["time"], len(tops)) + ds["levels"].shape
    ds["avt"] = ("time", "zi") + ds["levels"].dims, np.broadcast_to(
        np.reshape(tops, (1, -1, 1, 1, 1)), shape).copy()
    (folder / "data.nc").unlink()
    ds.to_netcdf(folder / "data.nc")


def test_the_kick_in_a_last_layer_thicker_than_the_table(tmp_path, monkeypatch, capsys):
    """The table ends at 100 m, the floor lies at 120 m: ``A_z`` falls to 0 there, and the
    particles below 100 m move, in the step and in a run with the field from its file.
    Mutant: the interfaces of the table as the axis -> 0.02 instead of 0.01 at 110 m, red."""
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=60.0)
    P, tops = 300, [0.06] * 4
    start = make_state(np.full(P, 0.5 * H), np.full(P, 0.5 * H), np.full(P, 110.0))
    field = _az(mesh, tops)
    value, slope = az_column_value_gradient(field, az_columns(mesh).z_levels, 0, 110.0, 120.0)
    np.testing.assert_allclose([value, slope], [0.01, -0.001], rtol=1e-13)
    end = _steps(start, _with(vel, field), mesh, 100.0, 1, **FIELD)
    want = np.array([_one_kick(110.0, value, slope, 100.0, i, 120.0 - BED_GAP) for i in range(P)])
    np.testing.assert_array_equal(end.z, want[:, 1])
    deep = _steps(start.replace(z=np.full(P, 119.9)), _with(vel, field), mesh, 3600.0, 5, **FIELD)
    assert (deep.z <= 120.0 - BED_GAP).all() and (deep.z != 119.9).all()

    _with_az(tmp_path, tops)
    path = contract._yaml(tmp_path, "sidea", "thick", np.tile([0.5, 0.5, 110.0], (P, 1)), dt=100,
                          three_d=True, numerics={"dt": 100, "integrator": "euler",
                                                  "temporal_interp": True,
                                                  **_mixing(az_enabled=True, var_az="avt")})
    _, _, out = contract._track(path)
    np.testing.assert_array_equal(out["z"][:, 0], want[:, 1])
    said = capsys.readouterr().out
    assert "A_z records:" in said, said
    assert kelp(["info", str(path)]) == 0


def test_a_surfaced_particle_gets_no_vertical_kick(tmp_path, monkeypatch):
    """The step function itself, which sees every particle as ALIVE.  Mutant: the mask not used
    in ``_apply_split_az_kick`` -> red."""
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=40.0)
    start = make_state(np.full(100, 0.5 * H), np.full(100, 0.5 * H), np.zeros(100))
    surfaced = np.arange(100) % 2 == 0
    end = _steps(start, vel, mesh, 600.0, 1, az_enabled=True, az_const=1e-2, surfaced=surfaced)
    np.testing.assert_array_equal(end.z != 0.0, ~surfaced)


def test_same_numbers_as_the_node_kick(tmp_path, monkeypatch):
    """The kernel of the node meshes, given the columns, the field and the bed of the cells."""
    mesh, vel, _, floor = _mesh(tmp_path, monkeypatch, bottom=30.0, dz=[10.0, 20.0, 30.0])
    rng = np.random.default_rng(10)
    P = 2000
    start = make_state(rng.uniform(-20, 20, P) * H, rng.uniform(-20, 20, P) * H,
                       rng.uniform(0.0, 59.9, P))
    field = _az(mesh, rng.uniform(1e-3, 1e-1, (3, mesh.sides.n_wet)))
    end = _steps(start, _with(vel, field), mesh, 900.0, 1, pid_offset=5, **FIELD)
    nn = find_nearest_nodes(mesh, start.lon, start.lat)
    cell, _ = find_containing_elements(mesh, start.lon, start.lat, nn)
    want = np.empty(P)
    _loop_az_kick_zlevel(start.z, np.ones(P, bool), cell, True, field, 0.0,
                         az_columns(mesh).z_levels, np.full(mesh.n_elements, 60.0 - BED_GAP), 900.0,
                         np.uint64(0), np.uint64(0), np.uint64(0), want, np.uint64(5))
    np.testing.assert_array_equal(end.z, want)
    assert (want != start.z).all()


def test_a_uniform_cloud_stays_uniform_under_az(tmp_path, monkeypatch):
    """Strong mixing between weak layers over an uneven floor, 48 h: the finer the sub-step, the
    closer the cloud stays to uniform over the layers; at 5 s it is.
    Mutants, each red at 5 s: no slope term; the fold at the interface below the floor."""
    dz = np.array([5.0, 5.0, 10.0, 20.0, 20.0])
    rng = np.random.default_rng(11)
    lev, bottom = _basin(rng, dz, 3, 5)
    mesh, vel, lev, floor = _mesh(tmp_path, monkeypatch, levels=lev, bottom=bottom, dz=dz)
    vel = _with(vel, _az(mesh, [1e-4, 2e-2, 5e-2, 4e-2, 1e-4]))
    start = _cloud(rng, floor, 40_000)
    found = []
    for n_sub in (6, 60, 720):
        end = _steps(start, vel, mesh, 3600.0, 48, az_n_sub=n_sub, **FIELD)
        count, share = (a.sum(axis=(0, 1)) for a in
                        _layers(end, lev, floor, np.r_[0.0, dz.cumsum()]))
        found.append((_chi2(count, share), count / count.sum() / share))
    chi = [c for c, _ in found]
    assert chi[0] > 10 * chi[1] > 100 * chi[2] and chi[2] < 3.0, chi
    np.testing.assert_allclose(found[2][1], 1.0, atol=0.05)
    assert found[0][1][-1] > 2.0                    # too long a step fills the lowest layer


#: ``A_z`` at the tops of the layers of ``contract.DZ``
MIXED = [1e-4, 2e-2, 5e-2, 1e-2]


def test_both_kicks_together(tmp_path, monkeypatch):
    """24 h of both kicks in the basin of the horizontal test: uniform over (cell, layer)."""
    rng = np.random.default_rng(3)
    lev, bottom = _basin(rng, contract.DZ, 1, 4)
    mesh, vel, lev, floor = _mesh(tmp_path, monkeypatch, levels=lev, bottom=bottom)
    end = _steps(_cloud(rng, floor, 100_000), _with(vel, _az(mesh, MIXED)), mesh, 3600.0, 24,
                 kh=100.0, az_n_sub=720, **FIELD)
    assert (end.status == ALIVE).all()
    assert 0.85 < _chi2(*_layers(end, lev, floor, contract.ZW)) < 1.2


def test_both_kicks_in_a_closed_flow(tmp_path, monkeypatch):
    """A gyre without divergence that closes on the shore, over a flat floor: the kicks add no
    error of their own to that of the flow."""
    a = 10.0 * M

    def psi(x, y):
        inside = (np.abs(x) < a) & (np.abs(y) < a)
        return np.where(inside, 0.3 * a * np.cos(0.5 * np.pi * x / a) * np.cos(0.5 * np.pi * y / a),
                        0.0)
    lev = np.zeros((2 * N, 2 * N), dtype=int)
    lev[N - 10:N + 10, N - 10:N + 10] = 4
    mesh, vel, lev, floor = _mesh(tmp_path, monkeypatch, contract.Flow.around(psi), levels=lev,
                                  bottom=40.0)
    start = _cloud(np.random.default_rng(12), floor, 100_000)
    alone = start
    for _ in range(24):
        alone = rk4_step(alone, vel, mesh, 3600.0, 1.0)
    end = _steps(start, _with(vel, _az(mesh, MIXED)), mesh, 3600.0, 24, step=rk4_step, kh=100.0,
                 az_n_sub=720, **FIELD)
    assert (alone.status == ALIVE).all() and (end.status == ALIVE).all()
    flow, both = (_chi2(*_layers(s, lev, floor, contract.ZW)) for s in (alone, end))
    assert both < flow + 0.15, (flow, both)


@pytest.mark.parametrize("time_dir", [1.0, -1.0])
def test_variance_of_az(tmp_path, monkeypatch, time_dir):
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=40.0)
    start = make_state(np.full(20_000, 0.5 * H), np.full(20_000, 0.5 * H), np.full(20_000, 50.0))
    end = _steps(start, vel, mesh, 60.0, 100, time_dir=time_dir, az_enabled=True, az_const=1e-3)
    np.testing.assert_allclose(end.z.var(), 2.0 * 1e-3 * 6000.0, rtol=0.03)


def test_the_drift_keeps_its_sign_backward(tmp_path, monkeypatch):
    """``A_z`` grows by 1e-3 per metre: the mean displacement of one step of 100 s is +0.1 m in
    both directions of time.  Mutant: the signed step in the drift -> -0.1 m backward, red."""
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=40.0)
    vel = _with(vel, _az(mesh, [0.01, 0.02, 0.04, 0.07]))
    P = 200_000
    start = make_state(np.full(P, 0.5 * H), np.full(P, 0.5 * H), np.full(P, 50.0))
    for time_dir in (1.0, -1.0):
        end = _steps(start, vel, mesh, 100.0, 1, time_dir=time_dir, **FIELD)
        np.testing.assert_allclose((end.z - 50.0).mean(), 0.1,
                                   atol=4.0 * math.sqrt(2.0 * 0.06 * 100.0 / P))


def test_step_functions_take_both_kicks(tmp_path, monkeypatch):
    rng = np.random.default_rng(13)
    lev, bottom = _basin(rng, contract.DZ, 1, 4)
    mesh, vel, lev, floor = _mesh(tmp_path, monkeypatch, levels=lev, bottom=bottom)
    vel, start = _with(vel, _az(mesh, MIXED)), _cloud(rng, floor, 2000)
    ends = [_steps(start, vel, mesh, 1800.0, 3, step=step, kh=100.0, az_n_sub=3, **FIELD)
            for step in (euler_step, rk2_step, rk4_step)]
    assert (ends[0].z != start.z).all() and (ends[0].lon != start.lon).mean() > 0.9
    for end in ends[1:]:
        _same(end, ends[0])


def test_what_the_step_does_not_support(tmp_path, monkeypatch):
    """Asked before anything else, also with no particle alive."""
    mesh, vel, *_ = _mesh(tmp_path, monkeypatch, bottom=40.0)
    dead = make_state([0.5 * H], [0.5 * H], [5.0])
    dead = dead.replace(status=np.array([OUTSIDE], dtype=np.int32))
    for args in (DiffusionStepArgs("uniform", 1.0, 2.0, 0, 0, 0),
                 DiffusionStepArgs("em", 1.0, 1.0, 0, 0, 0)):
        with pytest.raises(NotImplementedError, match="scheme 'uniform' with kh_x == kh_y only"):
            euler_step(dead, vel, mesh, 600.0, 1.0, diffusion=args)
    with pytest.raises(ValueError, match="composes with scheme='uniform' only"):
        euler_step(dead, vel, mesh, 600.0, 1.0,
                   diffusion=DiffusionStepArgs("m1", 1.0, 1.0, 0, 0, 0, az_enabled=True))
    alive = dead.replace(status=np.array([ALIVE], dtype=np.int32))
    with pytest.raises(ValueError, match="carries no az field"):
        euler_step(alive, vel, mesh, 600.0, 1.0, diffusion=_args(kh=1.0, **FIELD))
