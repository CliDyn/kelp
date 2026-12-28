"""Sigma levels that differ from node to node: the conversions of ``numerics/sigma_nodes.py`` and the
steps on them.  Everything synthetic.

The case by hand: 20 layers, 8 of 5 m at the surface and 4 of 5 m at the bed.  Column A has 100 m of
water, B, 5 km away, 200 m.  Level 3 lies 15 m deep in both, a share of 0.15 and of 0.075.

Each test names in its docstring the change of the source (mutant) that turns it red."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kelp.core.mesh import Mesh, build_node_to_elems, build_search, find_nearest_nodes
from kelp.engine import column
from kelp.engine.preflight import dz_min
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.numerics.sampling import sample_field
from kelp.numerics.vertical_sigma import _interp_w_sigma_barycentric_single, sigma_column_height
from kelp.numerics.sigma_nodes import carry, columns_at, layer, nominal, nominal_table
from tests._node_levels import STEP, M, field, generalized, particles, stream, strip

A_TO_B = np.array([-1000.0, 0.0, 5000.0, 10000.0, 15000.0])     # A at 0, B at 5000
#: levels far from equal, the same at all nodes
ONE = np.array([0.0, -0.02, -0.1, -0.5, -1.0])


def _bed(x):
    return 100.0 + 100.0 * np.asarray(x) / 5000.0


@pytest.fixture(scope="module")
def slope():
    return strip(A_TO_B, _bed, dy=2000.0)


def _at(mesh, x, y=300.0):
    x = np.atleast_1d(np.asarray(x, float))
    lon, lat = x / M, np.full(x.size, y / M)
    return columns_at(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat), np.ones(x.size, bool))


def _shares(x, nodes, bed=_bed):
    """The shares above the levels ``(K, P)`` at ``x``: linear between the nodes ``nodes``."""
    return np.array([np.interp(x, nodes, p) for p in -generalized(bed(nodes))])


# ---------------------------------------------------------------------------
# the conversions
# ---------------------------------------------------------------------------

def test_a_level_from_column_to_column(slope):
    """15 m at A, 15 m at B; half way the blended share, 0.1125 of 150 m.

    Mutant: ``carry`` gives ``q``."""
    x = np.array([0.0, 2500.0, 5000.0])
    p, share, ratio = carry(slope, _at(slope, 0 * x), np.full(3, 0.15), _at(slope, x))
    assert np.allclose(p * _bed(x), [15.0, 16.875, 15.0], rtol=0, atol=1e-9)
    assert np.allclose(share, 3 / 20, rtol=0, atol=1e-14)
    assert np.allclose(ratio, 0.05 / np.array([0.05, 0.0375, 0.025]))


def test_there_and_back_over_all_levels(slope):
    """Every share of A comes back from B, also in the thin and in the thick layers.

    Mutant: the fraction in the layer of the other column (``f`` from ``up1``, ``down1``)."""
    q = np.linspace(0.0, 1.0, 401)
    a, b = _at(slope, 0 * q), _at(slope, 0 * q + 5000.0)
    p, share, _ = carry(slope, a, q, b)
    back, again, _ = carry(slope, b, p, a)
    assert np.allclose(back, q, rtol=0, atol=1e-14) and np.allclose(share, again, rtol=0, atol=1e-13)
    assert np.allclose(nominal(slope, b, p), share, rtol=0, atol=1e-13)


def test_equal_tables_give_exactly_the_share():
    """Mutant: the levels blended as a plain sum of weights times values."""
    mesh = strip(A_TO_B, _bed, dy=2000.0, table=lambda h: np.repeat(ONE[:, None], h.size, 1))
    rng = np.random.default_rng(0)
    q, x = rng.uniform(0, 1, 500), rng.uniform(0, 14000, 500)
    p, _, ratio = carry(mesh, _at(mesh, x), q, _at(mesh, x[::-1], -700.0))
    assert np.array_equal(p, q) and np.all(ratio == 1.0)


def test_shares_outside_the_water(slope):
    """A stage above the surface or below the bed keeps its share, and reads the outer level.

    Mutant: the fraction of the outer layer carried on beyond its end."""
    p, share, ratio = carry(slope, _at(slope, [0.0, 0.0]), np.array([-0.01, 1.02]), _at(slope, [5000.0] * 2))
    assert list(p) == [-0.01, 1.02] and list(share) == [0.0, 1.0] and np.allclose(ratio, 2.0)


def test_the_middles_of_the_layers(slope):
    """At B layer 7 is 5 m, layer 8 17.5 m thick: a quarter of the way between their middles (37.5 m
    and 48.75 m) is a quarter of the way between the nominal ones, not where the layer number is.

    Mutant: ``centres`` ignored."""
    z = np.array([2.5, 37.5, 37.5 + 11.25 / 4, 40.0, 48.75, 197.5])
    s = 20 * nominal(slope, _at(slope, 0 * z + 5000.0), z / 200.0, centres=True)
    assert np.allclose(s, [0.5, 7.5, 7.75, 7.5 + 2.5 / 11.25, 8.5, 19.5], rtol=0, atol=1e-12)
    ends = nominal(slope, _at(slope, [5000.0] * 2), np.array([0.0, 1.0]), centres=True)
    assert np.allclose(ends, [0.0, 1.0], rtol=0, atol=1e-15)


@pytest.mark.parametrize("centres", [False, True])
def test_a_share_outside_the_water_lies_at_its_end(slope, centres):
    """Mutant: the share not held to 0 … 1."""
    assert np.array_equal(nominal(slope, _at(slope, [2500.0] * 2), np.array([-0.05, 1.05]), centres=centres), [0, 1])


def test_the_layer_and_its_share(slope):
    """Between A and B the layer has the mean share of the nodes, as at the elements of the model
    (``DZ1``): times the depth there 5.625 m, and not 5 m.

    Mutant: the thickness in metres blended instead of the share (a mean of products)."""
    k, part = layer(slope, _at(slope, [0.0, 2500.0, 5000.0]), np.array([0.16, 0.12, 0.9999]))
    assert list(k) == [3, 3, 19]
    assert np.allclose(part * _bed([0, 2500, 5000]), [5.0, 5.625, 5.0], rtol=0, atol=1e-12)


def _obtuse():
    """A triangle (0, 1, 3) over 100, 100 and 500 m; close to its long side the nearest node is 2, which lies in the
    triangle on the other side.  Also the levels of the nodes."""
    x, y = np.array([0.0, 20e3, 10e3, 10e3]), np.array([0.0, 0.0, -2e3, 10e3])
    h, tri = np.array([100.0, 100.0, 80.0, 500.0]), np.array([[0, 1, 3], [0, 2, 1]], np.int32)
    mesh = Mesh("obtuse", x / M, y / M, h, tri, x[tri].mean(1) / M, y[tri].mean(1) / M, *build_node_to_elems(4, tri),
                sigma=nominal_table(21), vertical_coord="sigma", sigma_nodes=1.0 + generalized(h))
    build_search(mesh)
    return mesh, -generalized(h)


def test_a_nearest_node_that_is_no_corner():
    """Mutant: only the elements of the nearest node searched."""
    mesh, levels = _obtuse()
    lon, lat = np.array([10e3, 8e3]) / M, np.array([500.0, 1000.0]) / M
    nearest = find_nearest_nodes(mesh, lon, lat)
    assert list(nearest) == [2, 2]
    c = columns_at(mesh, lon, lat, nearest, np.ones(2, bool))
    assert list(c.count) == [3, 3] and sorted(c.nodes[0]) == [0, 1, 3]
    want = levels[3, 0] + np.array([0.05, 0.1]) * (levels[3, 3] - levels[3, 0])
    assert np.allclose(carry(mesh, c, want, c)[1], 3 / 20, rtol=0, atol=1e-9)


def test_weights_on_an_edge(slope):
    """A particle 1 mm outside its element, on its edge: no weight is negative, and their sum is 1.

    Mutant: the weights as they are found."""
    y = np.array([-4000.0 - 1e-3, 4000.0 + 1e-3])
    lon, lat = np.full(2, 7000.0) / M, y / M
    c = columns_at(slope, lon, lat, find_nearest_nodes(slope, lon, lat), np.ones(2, bool))
    assert list(c.count) == [3, 3] and c.weights.min() == 0.0
    assert np.allclose(c.weights.sum(1), 1.0, rtol=0, atol=1e-15)


def test_outside_every_element_and_left_out(slope):
    """Beyond the last node its own levels; nothing for a particle that is not asked for.

    Mutant: no levels outside the elements (``n = 0``)."""
    lon, lat = np.array([15500.0, 0.0]) / M, np.zeros(2)
    c = columns_at(slope, lon, lat, find_nearest_nodes(slope, lon, lat), np.array([True, False]))
    assert list(c.count) == [1, 0]
    assert np.allclose(nominal(slope, c, np.array([15.0 / 400.0, 0.5])), [0.15, 0.0], rtol=0, atol=1e-14)


# ---------------------------------------------------------------------------
# the steps
# ---------------------------------------------------------------------------

def _go(mesh, state, vel, dt, n, name, time_dir=1.0, w_interp="barycentric", each=None, **kw):
    for i in range(n):
        more = kw if each is None else {**kw, **each(i)}
        state = STEP[name](state, vel, mesh, dt, time_dir, w_interp=w_interp, uv_interp="leastsq",
                           z0b_min=0.0, **more)
    return state


def _along(mesh, name, time_dir, w_interp):
    """From A to B (backward from B to A) in ten steps on level 3: the depths, and those of the level."""
    y = 300.0
    vel = field(mesh, 0.5 * np.cos(np.deg2rad(y / M)))
    state, z, x = particles(0.0 if time_dir > 0 else 5000.0, 15.0, y), [], []
    for _ in range(10):
        state = _go(mesh, state, vel, 1000.0, 1, name, time_dir, w_interp)
        z.append(state.z[0])
        x.append(state.lon[0] * M)
    return np.array(z), _shares(x, A_TO_B)[3] * _bed(x)


@pytest.mark.parametrize("time_dir", [1.0, -1.0])
@pytest.mark.parametrize("name", list(STEP))
def test_without_omega_a_particle_stays_on_its_level(slope, name, time_dir):
    """15 m at A, 15 m at B, and the depth of level 3 at every step between.

    Mutant: ``carry`` gives ``q`` (30 m at B)."""
    z, level = _along(slope, name, time_dir, "barycentric")
    assert abs(z[-1] - 15.0) < 1e-9
    assert np.abs(z - level).max() < 1e-9 and np.ptp(z) > 1.5


@pytest.mark.parametrize("name", list(STEP))
def test_the_level_with_the_height_of_the_plane(slope, name):
    """The same with ``w_interp: leastsq``, whose height over a plane bed is the same.

    Mutant: the levels of the nearest node."""
    z, level = _along(slope, name, 1.0, "leastsq")
    assert np.abs(z - level).max() < 1e-9


@pytest.mark.parametrize("name", list(STEP))
def test_a_level_past_a_nearest_node_that_is_no_corner(name):
    """Beside the node 2, 80 m deep, the water is 120 m deep, blended in the triangle that contains the particle.  The
    particle keeps its level: 3.

    Mutant: only the elements of the nearest node searched."""
    mesh, levels = _obtuse()
    share = levels[3, 0] + 0.05 * (levels[3, 3] - levels[3, 0])
    vel, state = field(mesh, 1.0), particles(3000.0, 120.0 * share, 500.0)
    for _ in range(7):
        state = _go(mesh, state, vel, 2000.0, 1, name)
        assert state.z[0] / share == pytest.approx(120.0, abs=1e-6)


def test_the_vertical_speed_where_the_nearest_node_is_no_corner():
    """``w_interp: barycentric`` blends the corners of the triangle that contains the particle, on one level table too.

    Mutant: only the elements of the nearest node searched."""
    mesh, _ = _obtuse()
    lon, lat = np.array([10e3]) / M, np.array([500.0]) / M
    w = np.tile([1.0, 1.0, 9.0, 3.0], (21, 1))
    got = _interp_w_sigma_barycentric_single(
        lon[0], lat[0], 30.0, find_nearest_nodes(mesh, lon, lat)[0], w, mesh.sigma, 1.0, mesh.depth, np.zeros(4), 0.5,
        mesh.nodes_lon, mesh.nodes_lat, mesh.node_to_elems, mesh.node_to_elems_count, mesh.elem_nodes)
    assert got[1] and got[0] == pytest.approx(0.95 * 1.0 + 0.05 * 3.0, abs=1e-9)


@pytest.mark.parametrize("name", list(STEP))
def test_the_level_in_a_tide(slope, name):
    """The levels stretch with the water: ``z`` is the share of level 3 of the water there and then.

    Mutant: the end of the step at the height of its start."""
    vel, eta = field(slope, 0.5), lambda t: 3.0 * np.sin(2 * np.pi * t / 20000.0)
    state = particles(0.0, 15.0)
    for i in range(10):
        ends = [np.full(slope.n_nodes, eta(1000.0 * (i + j))) for j in (0, 1)]
        state = _go(slope, state, vel, 1000.0, 1, name, sigma_eta_start=ends[0], sigma_eta_end=ends[1])
        x = state.lon * M
        want = _shares(x, A_TO_B)[3] * (_bed(x) + eta(1000.0 * (i + 1)))
        assert np.abs(state.z - want).max() < 1e-9


@pytest.mark.parametrize("name", list(STEP))
def test_a_step_from_a_thin_layer_into_a_thick_one(name):
    """500 m of water: layer 7 is 5 m thick, layer 8 55 m.  2 m down from 1 m above the level between
    them ends 1 m below it.

    Mutant: the layer number carried through the step at ``W / (H dp_k)`` (11 m below)."""
    mesh = strip(A_TO_B, lambda x: 500.0 + 0 * x, dy=2000.0)
    state = _go(mesh, particles(1000.0, 39.0), field(mesh, 0.0, w=2.0 / 3600.0), 3600.0, 1, name)
    assert abs(state.z[0] - 41.0) < 1e-9


@pytest.mark.parametrize("name, order", [("euler", 1), ("rk2", 2), ("rk4", 4)])
def test_the_order_of_the_steps(slope, name, order):
    """A flow through the levels over the slope, linear between two of them: with ``f`` the fraction of
    layer 10, ``df/dt = (a + b f) / (H dp)`` has the solution ``a + b f = (a + b f0) exp(b G)``, ``G`` the
    time integral of ``1 / (H dp)`` along the way.  Inside one element and one layer.

    Mutant: ``ratio`` 1."""
    k, a, b, u, x0, f0, time = 10, 3.0e-4, 2.4e-4, 0.5, 200.0, 0.2, 9000.0
    w = np.zeros((21, slope.n_nodes))
    w[k], w[k + 1] = a, a + b
    vel = field(slope, u, w)

    def level(x):
        up, down = _shares(x, A_TO_B)[k:k + 2] * _bed(x)
        return up, down - up

    t, weight = np.polynomial.legendre.leggauss(60)
    big = (weight / level(x0 + u * time * 0.5 * (t + 1))[1]).sum() * time / 2
    f = ((a + b * f0) * np.exp(b * big) - a) / b
    assert 0.5 < f < 0.95
    up, thick = level(x0 + u * time)
    start = level(x0)[0] + f0 * level(x0)[1]
    error = [abs(_go(slope, particles(x0, start), vel, time / n, n, name).z[0] - (up + f * thick))
             for n in (4, 8)]
    assert error[0] > 1e-9
    assert np.log2(error[0] / error[1]) == pytest.approx(order, abs=0.35)


@pytest.mark.parametrize("w_interp", ["barycentric", "leastsq"])
def test_an_even_mixture_stays_even(w_interp):
    """A periodic channel, 100 to 500 m deep, with a flow along and through the sloping levels whose
    ``omega`` is the sum the model makes (``stream``): 1.5 days in steps of an hour, up to 11 km long, leave every
    layer its share of the 40,000 particles.  With ``leastsq`` the water ends where that method has the bed.

    Mutants: ``ratio`` 1; ``W`` read at the same share of every column; the levels of the nearest node
    with the height of the triangle."""
    length, n = 60e3, 240
    dx = length / n
    nodes, wide = dx * np.arange(n + 1), dx * np.arange(-90, n + 91)

    def bed(x):
        return 300.0 + 200.0 * np.sin(2 * np.pi * np.asarray(x) / length)

    mesh = strip(wide, bed)

    def height(x, y):
        lon, lat = x / M, y / M
        return sigma_column_height(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat), np.zeros(mesh.n_nodes),
                                   np.ones(x.size, bool), w_interp)

    vel = field(mesh, *stream(mesh, lambda k, x: 12.0 * k + 20.0 * np.sin(np.pi * k / 20)
                              * np.cos(2 * np.pi * x / length)))
    rng = np.random.default_rng(1)
    x, y = rng.uniform(0, length, 120_000), rng.uniform(-0.8 * dx, 0.8 * dx, 120_000)
    keep = np.flatnonzero(rng.uniform(0, 510, x.size) < height(x, y))[:40_000]
    x, y = x[keep], y[keep]
    state = particles(x, rng.uniform(0, 1, x.size) * height(x, y), y)
    for _ in range(36):
        state = _go(mesh, state, vel, 3600.0, 1, "rk4", w_interp=w_interp)
        state = state.replace(lon=np.mod(state.lon * M, length) / M)
    assert np.all(state.alive_mask)
    at = state.lon * M
    held = np.bincount((state.z / height(at, state.lat * M) >= _shares(at, nodes, bed)[1:-1]).sum(0), minlength=20)
    fine = np.tile((np.arange(24_000) + 0.5) * length / 24_000, 9)
    across = np.repeat(np.linspace(-0.7, 0.7, 9) * dx, 24_000)
    volume = (height(fine, across) * np.diff(_shares(fine, nodes, bed), axis=0)).sum(1)
    want = x.size * volume / volume.sum()
    assert np.abs((held - want) / np.sqrt(want)).max() < 4.0


# ---------------------------------------------------------------------------
# fields on the levels of the nodes
# ---------------------------------------------------------------------------

def _mixed(mesh, x, z, az, hours, n_sub=20):
    """Still water with the vertical diffusivity ``az (K, N)``: the depths after ``hours``."""
    state = particles(x, z, 300.0)
    vel = field(mesh, 0.0, az=np.ascontiguousarray(np.broadcast_to(az, (21, mesh.n_nodes)), float))
    for i in range(hours):
        args = DiffusionStepArgs("uniform", 0.0, 0.0, 5, 0, i, az_enabled=True, az_n_sub=n_sub,
                                 az_requires_field=True)
        state = _go(mesh, state, vel, 3600.0, 1, "euler", diffusion=args)
    return state.z


def test_the_vertical_mixing_ends_at_its_level(slope):
    """Mixed over the upper 8 layers and not at all below: at B, with 200 m of water, these are 40 m.  A
    cloud at 10 m fills them evenly in a day and goes no deeper.

    Mutant: ``az_columns`` gives the nominal axis (0.4 of the water, 80 m)."""
    az = np.where(np.arange(21) < 8, 0.05, 0.0)[:, None]
    z = _mixed(slope, np.full(4000, 5000.0), 10.0, az, 24)
    assert z.max() < 40.0
    count = np.histogram(z, np.linspace(0.0, 40.0, 9))[0]
    assert np.abs(count - 500).max() < 4 * np.sqrt(500)


def test_an_even_column_between_the_nodes_stays_even(slope):
    """Half way from A to B, in 150 m of water, with a diffusivity that differs from layer to layer.

    Mutant: the kick made in the column of the nearest node, to which and back the layer number leads."""
    az = 10.0 ** np.random.default_rng(3).uniform(-4, -1, 21)[:, None]
    z0 = np.random.default_rng(4).uniform(0.0, 150.0, 20_000)
    z = _mixed(slope, np.full(z0.size, 2400.0), z0 * 148.0 / 150.0, az, 24)
    assert np.abs(z - z0).mean() > 5.0
    count = np.histogram(z, np.linspace(0.0, 148.0, 21))[0]
    assert np.abs(count - 1000).max() < 4 * np.sqrt(1000)


def test_a_cloud_spreads_in_metres_of_water(slope):
    """The variance after 2 hours of 5e-3 m2/s is ``2 A t``.

    Mutant: the kick stretched by 1 and not by the height of the water."""
    z = _mixed(slope, np.full(20_000, 2500.0), 70.0, 5e-3, 2)
    assert z.var() == pytest.approx(2 * 5e-3 * 7200.0, rel=5 * np.sqrt(2 / 20_000))
    assert z.mean() == pytest.approx(70.0, abs=0.3)


@pytest.mark.parametrize("method", ["leastsq", "barycentric", "nearest", "idw"])
def test_a_scalar_of_the_layers_over_sloping_levels(slope, method):
    """A temperature linear in metres, given at the middles of the layers of every node, is exact at every
    depth between them.

    Mutant: the levels of the mesh (nominal) read at every neighbour."""
    x = np.linspace(200.0, 9000.0, 60)
    z = np.linspace(5.0, 90.0, 60)
    depth = (1.0 - slope.sigma_nodes) * slope.depth
    temp = 20.0 - 0.1 * 0.5 * (depth[:-1] + depth[1:])
    got = sample_field(temp, slope, x / M, np.full(60, 300.0 / M), z, eta=np.zeros(slope.n_nodes), method=method)
    assert np.allclose(got, 20.0 - 0.1 * z, rtol=0, atol=1e-5)      # a layer is held in single precision


@pytest.mark.parametrize("method", ["leastsq", "barycentric", "nearest", "idw"])
def test_a_scalar_of_the_levels_over_sloping_levels(slope, method):
    """The number of the level, given at the levels: the particle on level 9.5 of its column reads 9.5.
    (Among the equal layers at the surface a wrong height of the water would cancel.)

    Mutants: the depth of the particle, not the nominal one, given to the kernels; the height of the nearest node
    for every method."""
    x = np.array([600.0, 2600.0, 4000.0, 7000.0])
    here = _at(slope, x)
    k = np.repeat(np.arange(21.0)[:, None], slope.n_nodes, 1)
    p = _shares(x, A_TO_B)
    H = _bed(x) if method != "nearest" else _bed(np.array([0.0, 5000.0, 5000.0, 5000.0]))
    if method == "idw":
        H = sample_field(slope.depth, slope, x / M, np.full(4, 300.0 / M), method="idw")
    z = 0.5 * (p[9] + p[10]) * H
    assert here.count.tolist() == [3] * 4
    lon, lat = np.append(x, 0.0) / M, np.full(5, 300.0 / M)
    nearest = np.append(find_nearest_nodes(slope, lon[:4], lat[:4]), -1)
    got = sample_field(k, slope, lon, lat, np.append(z, 10.0), nearest=nearest, eta=np.zeros(slope.n_nodes),
                       method=method)
    assert np.allclose(got[:4], 9.5, rtol=0, atol=1e-5) and np.isnan(got[4])


# ---------------------------------------------------------------------------
# what the modules read
# ---------------------------------------------------------------------------

def test_the_thickness_of_the_layer_of_a_particle(slope):
    """At A, B and half way: 5 m, 5 m and, by the blended shares, ``(0.05 + 0.025) / 2`` of 150 m; layer 10
    at B has 17.5 m.  The particles are just released: none has a nearest node yet.

    Mutants: the layers of the nominal table; the nearest node of the state (-1, the last of the mesh)."""
    x, z = np.array([0.0, 2500.0, 5000.0, 5000.0]), np.array([12.0, 14.0, 12.0, 80.0])
    state = particles(x, z, 300.0)
    step = SimpleNamespace(_mesh=slope, _codes=(1,), _numerics=SimpleNamespace(Dmin=0.5, w_interp="barycentric"))
    assert np.all(state.nearest_node == -1)
    mask, nearest = column.UpdateStep._columns(step, state)
    got = column.UpdateStep._layer_arrays(step, state, mask, nearest, eta=np.zeros(slope.n_nodes))
    assert got["layer"].tolist() == [2.0, 2.0, 2.0, 10.0]
    assert np.allclose(got["layer_dz"], [5.0, 5.625, 5.0, 17.5], rtol=0, atol=1e-9)


def test_the_share_of_the_lowest_layer(slope):
    """5 m of 100, 200 and (blended shares) 150 m; at the centre of a triangle ``DZ1``, the mean of its nodes.

    Mutants: that of the nominal table, 1/20; that of the nearest node."""
    tri = slope.elem_nodes[4]
    centre = slope.nodes_lon[tri].mean() * M
    state = particles(np.array([0.0, 5000.0, 2500.0, centre]), 1.0,
                      np.array([300.0, 300.0, 300.0, slope.nodes_lat[tri].mean() * M]))
    state = state.replace(nearest_node=find_nearest_nodes(slope, state.lon, state.lat))
    want = [0.05, 0.025, 0.0375, np.diff(1.0 - slope.sigma_nodes[-2:, tri], axis=0).mean()]
    assert np.allclose(column._bed_share(slope, state, np.ones(4, bool)), want, rtol=0, atol=1e-12)


def test_the_thinnest_layer():
    """The median over the nodes of the thinnest layer of each; one table gives the number it gave.

    Mutant: the thinnest layer of all nodes times the median depth."""
    depth, one = np.array([100.0, 200.0, 400.0, 0.0]), np.array([1.0, 0.9, 0.4, 0.0])
    nodes = np.array([[1.0, 0.95, 0.0], [1.0, 0.8, 0.0], [1.0, 0.99, 0.0], [1.0, 0.999, 0.0]]).T
    assert dz_min("sigma", None, depth, 0.0, 1.0, sigma=nodes) == pytest.approx(5.0)
    assert dz_min("sigma", None, depth, 0.0, 1.0, sigma=np.repeat(one[:, None], 4, 1)) == pytest.approx(
        dz_min("sigma", None, depth, 0.0, 1.0, sigma=one))


# ---------------------------------------------------------------------------
# u linear in depth, and steps across levels, over the slope
# ---------------------------------------------------------------------------

#: speeds of the layers that change most between the thin and the thick ones
SPEEDS = np.where(np.arange(20) < 8, 0.5, 1.5) + 0.02 * np.arange(20)


def _linear_u(x, level):
    """u on ``level`` (a layer number) at ``x`` over the slope, linear in depth between the middles."""
    p = _shares(np.atleast_1d(x), A_TO_B)[:, 0]
    return np.interp(np.interp(level, np.arange(21), p), 0.5 * (p[1:] + p[:-1]), SPEEDS)


@pytest.mark.parametrize("name", list(STEP))
def test_u_linear_in_depth_on_a_sloping_level(slope, name):
    """One step of 1000 s from A on the level 8.1, between a layer of 5 m and one of 7.5 m there: the stages of
    the scheme by hand, each with the middles of the layers where it is.

    Mutants: the layer number for the place among the middles; the levels where the step began."""
    dt, level = 1000.0, 8.1
    vel = field(slope, SPEEDS[:, None], uv_vertical="layer_linear")
    z = np.interp(level, np.arange(21), _shares(np.array([200.0]), A_TO_B)[:, 0]) * _bed(200.0)
    got = _go(slope, particles(200.0, z, 0.0), vel, dt, 1, name).lon[0] * M

    def f(x):
        return _linear_u(x, level)
    k1 = f(200.0)
    k2 = f(200.0 + 0.5 * dt * k1)
    k3 = f(200.0 + 0.5 * dt * k2)
    k4 = f(200.0 + dt * k3)
    way = {"euler": k1, "rk2": k2, "rk4": (k1 + 2 * k2 + 2 * k3 + k4) / 6}[name]
    assert got == pytest.approx(200.0 + dt * way, abs=1e-3)


@pytest.mark.parametrize("uv_vertical", ["layer", "layer_linear"])
def test_u_of_the_statistics_over_the_slope(slope, uv_vertical):
    """Half way from A to B, on both sides of the level 8, which lies 48.75 m deep there.

    Mutants: ``z / H`` for the place among the middles; the depth for the nominal one."""
    from kelp.statistics.base import Bracket, StepFields
    from kelp.statistics.sampler import EndpointSampler
    x = 2500.0
    p = _shares(np.array([x]), A_TO_B)[:, 0]
    level = np.array([7.4, 7.9, 8.2, 9.0, 15.8])
    state = particles(np.full(5, x), np.interp(level, np.arange(21), p) * _bed(x), 0.0)
    state = state.replace(nearest_node=find_nearest_nodes(slope, state.lon, state.lat))
    vel = field(slope, SPEEDS[:, None], uv_vertical=uv_vertical)
    numerics = SimpleNamespace(uv_interp="leastsq", w_interp="barycentric", Dmin=0.5, z0b_min=0.0,
                               edge_leastsq_bc="freeslip")
    sampler = EndpointSampler(mesh=slope, mode=SimpleNamespace(), numerics=numerics, three_d=True)
    now = Bracket(vel, vel, 0.0)
    sampler.bind(0, state, state, StepFields(start=now, end=now, mesh=slope, numerics=numerics))
    u, _ = sampler.sample_uv("start", np.ones(5, bool))
    want = SPEEDS[level.astype(int)] if uv_vertical == "layer" else [_linear_u(x, s) for s in level]
    assert np.allclose(u, want, rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", ["rk4", "rk2"])
def test_a_step_across_a_level_along_the_slope(slope, name):
    """From a thin layer into the thick one below it (level 8, 44.2 m deep at the start), on the way from A to B: one
    step of 400 s ends where 400 steps of 1 s end, within the 9 cm the kink at the level costs.

    Mutant: ``ratio`` of the layer in which the step began (77 cm)."""
    vel = field(slope, 3.0, 0.012)
    state = particles(1500.0, 43.0, 0.0)
    fine = _go(slope, state, vel, 1.0, 400, "rk4").z[0]
    one = _go(slope, state, vel, 400.0, 1, name).z[0]
    assert fine > 48.0 and one == pytest.approx(fine, abs=0.12)


# ---------------------------------------------------------------------------
# levels written at every node that are one table
# ---------------------------------------------------------------------------

def _twins(**kw):
    """The same mesh with one table, and with it written at every node."""
    x = np.linspace(0.0, 15000.0, 7)
    return [strip(x, _bed, dy=2000.0, table=t, **kw)
            for t in (ONE, lambda h: np.repeat(ONE[:, None], h.size, 1))]


@pytest.mark.parametrize("w_interp", ["leastsq", "barycentric", "nearest", "idw"])
@pytest.mark.parametrize("name", list(STEP))
def test_one_table_at_every_node(name, w_interp):
    """The depths of the path of one table, for u in layers: every kernel reads the same place.

    Mutants, one at a time: ``z`` for the nominal depth in ``_compute_layers`` or ``_compute_w``."""
    _compare(name, w_interp, "layer")


@pytest.mark.parametrize("name", list(STEP))
def test_one_table_at_every_node_with_u_linear_in_depth(name):
    """Mutant: ``_sigma_uv_coord`` without ``centres``, or without the levels."""
    _compare(name, "leastsq", "layer_linear")


def _compare(name, w_interp, uv_vertical):
    rng = np.random.default_rng(5)
    x, y, p = rng.uniform(2000, 5000, 300), rng.uniform(-3000, 3000, 300), rng.uniform(0.001, 0.99, 300)
    out = []
    for mesh in _twins():
        u = np.array([0.5, 0.3, -0.1, 0.4])[:, None] * (1 + 20 * mesh.elem_center_lon)
        w = np.array([0.0, 1e-4, -4e-4, 8e-4, 0.0])[:, None] * (1 + 10 * mesh.nodes_lon)
        vel = field(mesh, u, w, eta=mesh.nodes_lon * 10, uv_vertical=uv_vertical)
        out.append(_go(mesh, particles(x, p * _bed(x), y), vel, 900.0, 8, name, w_interp=w_interp))
    one, nodes = out
    assert np.all(one.alive_mask) and np.abs(one.z - p * _bed(x)).max() > 1.0
    assert np.abs(one.z - nodes.z).max() < 1e-9
    assert np.abs(one.lon - nodes.lon).max() * M < 1e-6


def test_the_nominal_table():
    assert np.array_equal(nominal_table(5), [1.0, 0.75, 0.5, 0.25, 0.0])
