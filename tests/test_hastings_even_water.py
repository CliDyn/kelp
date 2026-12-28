"""Water that is filled evenly stays even under the horizontal kick of ``numerics.diffusion.scheme:
hastings1970``, and a cloud spreads as the diffusion equation says.

Closed basins with a bed that slopes or falls in steps and a diffusivity that varies by more than a
factor of 10 in x and in depth, with noise from column to column; ``A_z`` is on.  The particles are
counted in blocks of columns and classes of depth and compared with the volume of the water in each,
computed here and not by the code under test.  Pass: chi-square per degree of freedom below
``1 + 5 sqrt(2 / dof)``.
"""
from dataclasses import replace

import numpy as np
import pytest
import yaml
from scipy.spatial import cKDTree

from kelp.core.config import load_config
from kelp.core.geometry import METERS_PER_DEG_LAT as M
from kelp.numerics.integrators import euler_step
from kelp.readers import _open_run_dataset, _prepare_dataset, get_reader, load_run_mesh
from tests import _kh_cases as kc
from tests import test_nemo_cgrid3d
from tests import test_side_diffusion as side
from tests import test_side_reader_contract as contract
from tests.test_hastings_kick import ALIVE, _args, _node_mesh, _state, _still
from tests.test_kick_at_bed import _chi2 as _pixel_chi2
from tests.test_kick_at_bed import _even, _healpix
from tests.test_side_reader_contract import two_names  # noqa: F401  (registers the reader)


def _chi2(count, share, least=200.0, axis=0):
    """Chi-square per degree of freedom and its bound ``1 + 5 sqrt(2 / dof)`` over the bins that
    expect at least ``least`` particles; the depth is the ``axis`` of both arrays."""
    want = share / share.sum() * count.sum()
    use = want >= least
    dof = int(use.sum()) - 1
    depth = tuple(i for i in range(count.ndim) if i != axis)        # the population of each class
    np.testing.assert_allclose(count.sum(axis=depth), want.sum(axis=depth), rtol=0.05, atol=100)
    assert dof > 40 and want[use].sum() > 0.6 * count.sum()
    return ((count - want)[use] ** 2 / want[use]).sum() / dof, 1.0 + 5.0 * np.sqrt(2.0 / dof)


def _node_basin():
    """A closed basin at 60 N, 111 x 111 km with nodes 4 km apart: shelf, terrace and basin with a
    bank, slopes between them.  ``K`` 5 to 3000 m2/s: a front in x, decay with depth, noise from node to
    node.  The columns are those of the nearest node, found here by a search of its own."""
    levels = np.array([0, 25, 50, 100, 150, 200, 300, 400.0])

    def depth(x, y):
        d = np.interp(x, [0.0, 0.55, 0.75, 1.05, 1.25, 2.0], [90.0, 90.0, 200.0, 200.0, 400.0, 400.0])
        return np.where((x - 1.5) ** 2 * 0.25 + (y - 60.4) ** 2 < 0.15 ** 2, 50.0, d)
    mesh = _node_mesh(np.linspace(0, 2, 29), np.linspace(60, 61, 29), levels, depth)
    lon, rng = mesh.nodes_lon, np.random.default_rng(3)
    mids = 0.5 * (levels[1:] + levels[:-1])
    kh = ((80 + 900 / (1 + np.exp(-(lon - 0.9) / 0.15))) * np.exp(rng.normal(0, 0.4, lon.size))
          * np.exp(-mids[:, None] / 200))

    def xyz(x, y):
        x, y = np.deg2rad(x), np.deg2rad(y)
        return np.c_[np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)]
    x = (np.arange(1200) + 0.5) / 600
    s0, s1 = np.sin(np.deg2rad([60.0, 61.0]))
    y = np.rad2deg(np.arcsin(s0 + (s1 - s0) * (np.arange(600) + 0.5) / 600))      # equal areas
    gx, gy = (a.ravel() for a in np.meshgrid(x, y))
    bed = mesh.depth[cKDTree(xyz(mesh.nodes_lon, mesh.nodes_lat)).query(xyz(gx, gy))[1]]
    edges = np.array([0, 25, 50, 100, 200, 300, 400.0])

    def bins(lon, lat):
        return np.clip((lon * 4).astype(int), 0, 7) * 4 + np.clip(((lat - 60) * 4).astype(int), 0, 3)
    share = np.stack([np.bincount(bins(gx, gy), np.clip(bed - a, 0, b - a), 32)
                      for a, b in zip(edges[:-1], edges[1:])])

    def cloud(n):
        i = rng.choice(gx.size, n, p=bed / bed.sum())
        dx, dy = rng.uniform(-0.5, 0.5, (2, n))
        state = _state(mesh, gx[i] + dx / 600, gy[i] + 0 * dy, rng.uniform(0, bed[i]))
        return state.replace(z=np.minimum(state.z, mesh.depth[state.nearest_node]))

    def count(state):
        k = np.clip(np.searchsorted(edges, state.z, side="left") - 1, 0, edges.size - 2)
        return np.bincount(k * 32 + bins(state.lon, state.lat), minlength=share.size).reshape(share.shape)
    return mesh, _still(mesh, kh), cloud, count, share


def _walk(mesh, vel, state, n, dt, **kw):
    done = 0
    for g in range(n):
        new = euler_step(state, vel, mesh, dt, 1.0, diffusion=_args(
            mesh, g, az_enabled=True, az_const=1e-2, **kw))
        done += np.count_nonzero(np.abs(new.lon - state.lon) > 1e-9)
        state = new
    return state, done / (n * state.n_particles)


def test_even_water_stays_even_on_nodes():
    """60 kicks of up to 6 km: the particles stay even over blocks of columns and classes of depth, by
    the volume of the water in each, and none is lost.

    Mutants, each red: every kick accepted; a kick below the bed put on the bed; ``K`` at the end that
    of the start's column; the line over land no longer looked at is not seen here (the basin has none)."""
    mesh, vel, cloud, count, share = _node_basin()
    start = cloud(60_000)
    first, bound = _chi2(count(start), share)
    end, accepted = _walk(mesh, vel, start, 60, 7200.0)
    last, _ = _chi2(count(end), share)
    print(f"chi2/dof {first:.2f} -> {last:.2f}, bound {bound:.2f}, accepted {accepted:.3f}")
    assert (end.status == ALIVE).all() and (end.z <= mesh.depth[end.nearest_node]).all()
    assert 0.6 < accepted < 0.95
    assert first < bound and last < bound


def test_even_water_stays_even_on_cells(tmp_path, monkeypatch):
    """A closed basin of 20 x 20 cells with 1 to 4 layers, thinner lowest layers, three dry cells
    inside and ``K`` from 2 to 400 m2/s with noise from cell to cell, 60 kicks of up to 1.7 km.

    Mutants, each red: every kick accepted; the kick below the bed done; ``K`` at the end from the column
    of the start."""
    rng = np.random.default_rng(3)
    lev, bottom = side._basin(rng, contract.DZ, 1, 4)
    mesh, vel, lev, floor = side._mesh(tmp_path, monkeypatch, levels=lev, bottom=bottom)
    x = mesh.elem_center_lon / side.H
    kh = (20 + 130 / (1 + np.exp(-x / 1.5))) * np.exp(rng.normal(0, 0.4, x.size)) * np.exp(
        -0.5 * np.arange(4)[:, None])
    vel = replace(vel, scalars={"Kh": kh})
    start = side._cloud(rng, floor, 80_000)
    end, accepted = _walk(mesh, vel, start, 60, 3600.0)

    def blocks(a):                                     # 2 x 2 cells
        return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, a.shape[2]).sum(axis=(1, 3))
    count, share = (blocks(a) for a in side._layers(end, lev, floor, contract.ZW))
    last, bound = _chi2(count, share, least=100.0, axis=2)
    print(f"chi2/dof {last:.2f}, bound {bound:.2f}, accepted {accepted:.3f}")
    assert (end.status == ALIVE).all() and 0.5 < accepted < 0.95
    assert last < bound


def _boxes(x0, y0, dx, dy, bed, lon, lat, z, classes):
    """Counts and volumes in blocks of 2 x 2 cells and ``classes`` of depth: cells ``dx`` x ``dy`` (deg)
    from ``x0, y0`` on with the beds ``bed (rows, columns)``, 0 on land."""
    ny, nx = bed.shape
    i, j = np.floor((lon - x0) / dx).astype(int), np.floor((lat - y0) / dy).astype(int)
    assert ((i >= 0) & (i < nx) & (j >= 0) & (j < ny)).all() and (z <= bed[j, i]).all()
    k = np.clip(np.searchsorted(classes, z, side="right") - 1, 0, len(classes) - 2)
    block = (j // 2) * nx + i // 2
    size = len(classes) - 1, nx * ny
    count = np.bincount(k * size[1] + block, minlength=size[0] * size[1]).reshape(size)
    width = np.cos(np.deg2rad(y0 + dy * (np.arange(ny) + 0.5)))[:, None]
    jj, ii = np.mgrid[:ny, :nx]
    share = np.stack([np.bincount((jj // 2 * nx + ii // 2).ravel(),
                                  (width * np.clip(bed - a, 0.0, b - a)).ravel(), size[1])
                      for a, b in zip(classes[:-1], classes[1:])])
    return count, share


def _roms(folder):
    """Mesh and velocity of the file ``a.nc``."""
    config = {"type": "roms", "meshpath": str(folder / "a.nc")}
    raw = kc._raw(folder, config, {"ncinput": str(folder / "a.nc"), "inicloud": "none.dat", "output_path": "t.nc"})
    (folder / "run.yaml").write_text(yaml.safe_dump(raw))
    config, reader = load_config(str(folder / "run.yaml")), get_reader("roms")
    mesh = load_run_mesh(reader, config)
    ds = _open_run_dataset(reader, mesh, config)
    _prepare_dataset(reader, mesh, ds, config.mode)
    return mesh, reader.read_velocities(ds, 0, mesh, config.mode)


@pytest.mark.parametrize("kind", ["moving", "terrain"])
def test_even_water_stays_even_on_other_layers(tmp_path, kind):
    """Layers that move with the surface, each column stretched by its own factor of 0.8 to 1.2, and
    layers that follow the bottom (from 20 to 80 m within 20 cells, with noise): a basin of 20 x 20
    cells with a wall, ``K`` over more than a factor of 10 in x and depth.

    Mutants, each red: every kick accepted; ``K`` at the end from the column of the start.  (Layers taken
    with another thickness at both ends keep the water even too: ``test_hastings_kick.py`` tells them.)"""
    rng, n = np.random.default_rng(8), 60_000
    ny = nx = 22
    land = np.zeros((ny, nx), bool)
    land[[0, -1]] = land[:, [0, -1]] = True
    land[3:12, 11] = True
    if kind == "moving":
        levels = np.where(land, 0, rng.integers(2, 6, (ny, nx)))
        mesh = side._nemo_mesh(levels)
        vel, dt, d = side._at_rest(mesh), 7200.0, (0.1, 0.1)
        stretch = rng.uniform(0.8, 1.2, mesh.n_elements)
        vel = replace(vel, stretch=stretch)
    else:
        from tests._roms_files import Case, make
        h = np.linspace(20.0, 80.0, nx) + rng.uniform(-5, 5, (ny, nx))
        c = Case(h=h, mask=(~land).astype(int), K=6)
        still = np.zeros((1, 6, ny, nx))
        make(tmp_path / "a.nc", c, still[..., 1:], still[:, :, 1:], still[:, 0])
        mesh, vel = _roms(tmp_path)
        stretch, dt, d = None, 3600.0, (0.02, 0.01)
    west, _, south, _ = side._rectangle(mesh)
    x0, y0 = west - d[0], south - d[1]                      # the ring of land has no cells everywhere
    e = np.arange(mesh.sides.n_wet)
    i, j = (np.floor((a[e] - b) / w).astype(int) for a, b, w in (
        (mesh.elem_center_lon, x0, d[0]), (mesh.elem_center_lat, y0, d[1])))
    bed = np.zeros((ny, nx))
    bed[j, i] = levels[j, i] * test_nemo_cgrid3d.DZ * stretch[e] if kind == "moving" else h[j, i]
    size = 100.0 if kind == "moving" else 4.0               # K of kicks of about half a cell
    layers = mesh.sides.vertical.n_layers
    kh = size * (1 + 9 / (1 + np.exp(-(mesh.elem_center_lon - west - 10 * d[0]) / (1.5 * d[0])))) * np.exp(
        rng.normal(0, 0.4, mesh.n_elements)) * np.exp(-0.6 * np.arange(layers))[:, None]
    vel = replace(vel, scalars={"Kh": kh})
    pick = rng.choice(bed.size, n, p=(bed / bed.sum()).ravel())
    jj, ii = np.unravel_index(pick, bed.shape)
    start = _state(mesh, x0 + d[0] * (ii + rng.uniform(1e-6, 1 - 1e-6, n)),
                   y0 + d[1] * (jj + rng.uniform(1e-6, 1 - 1e-6, n)), rng.uniform(0, 1, n) * (bed[jj, ii] - 2e-3))
    classes = np.linspace(0.0, bed.max(), 7)
    end, accepted = _walk(mesh, vel, start, 60, dt)
    last, bound = _chi2(*_boxes(x0, y0, *d, bed, end.lon, end.lat, end.z, classes), least=100.0)
    print(f"{kind}: chi2/dof {last:.2f}, bound {bound:.2f}, accepted {accepted:.3f}")
    assert (end.status == ALIVE).all() and 0.5 < accepted < 0.97
    assert last < bound


def test_even_water_stays_even_on_pixels():
    """The mesh made of the centres of HEALPix pixels, 200 km wide, with a bed from 20 to 200 m and ``K``
    over a factor of 20 along the equator.  Mutant: every kick accepted."""
    mesh = _healpix()
    rng = np.random.default_rng(5)
    kh = (1e4 + 2e5 / (1 + np.exp(-mesh.nodes_lon / 5))) * np.exp(rng.normal(0, 0.3, mesh.nodes_lon.size))
    vel = _still(mesh, kh * np.exp(-0.2 * np.arange(10))[:, None])
    start = _even(mesh, 30_000, 4)
    end, accepted = _walk(mesh, vel, start, 60, 43200.0)
    after, bins = _pixel_chi2(mesh, end, 12, 10)
    print(f"pixels: chi2/dof {after:.2f}, {bins} bins, accepted {accepted:.3f}")
    assert (end.status == ALIVE).all() and 0.4 < accepted < 0.95
    assert bins > 60 and after < 1.0 + 5.0 * np.sqrt(2.0 / bins)


def test_a_cloud_spreads_as_the_diffusion_equation_says():
    """A cloud where ``K`` grows with x by 0.03 m/s: with ``K = a + b x`` its mean moves by ``b t`` and
    its variance in y grows by ``2 (a t + b^2 t^2 / 2)``.  A quarter of the step halves the error.

    Mutant: every kick accepted (the mean stays)."""
    b, a, t = 0.03, 1000.0, 28800.0
    xs = np.linspace(-1, 1, 201)                       # 1.1 km: K in steps of 33 m2/s
    mesh = _node_mesh(xs, np.linspace(-1, 1, 21), [0.0, 100.0], lambda x, y: 100.0 + 0 * x)
    vel = _still(mesh, np.maximum(a + b * mesh.nodes_lon * M, 1.0)[None])
    n, mean, spread = 400_000, [], []
    for dt in (14400.0, 3600.0):
        state = _state(mesh, np.zeros(n), np.zeros(n), np.full(n, 50.0))
        for g in range(int(t / dt)):
            state = euler_step(state, vel, mesh, dt, 1.0, diffusion=_args(mesh, g))
        assert (state.status == ALIVE).all()
        mean.append(state.lon.mean() * M / (b * t))
        spread.append((state.lat * M).var() / (2 * a * t))
    print("mean and variance relative to the solution, long and short step:", mean, spread)
    assert abs(mean[1] - 1.0) < 0.1 and abs(spread[1] - 1.0) < 0.1
    assert abs(mean[1] - 1.0) < abs(mean[0] - 1.0)
    assert abs(spread[1] - 1.0) < 0.6 * abs(spread[0] - 1.0)
