"""The horizontal kick of ``numerics.diffusion.scheme: hastings1970`` (``numerics/varying_kh.py``), on a
triangle mesh with z-levels and on a mesh with velocities on the cell sides.

A kick is done as a whole or not at all, and a kick and the one back are treated alike, so water that is
filled evenly stays even (``test_hastings_even_water.py``).  The steps are called directly; whole runs:
``test_hastings_runs.py``.
"""
from dataclasses import replace
from types import SimpleNamespace

import numba
import numpy as np
import pytest

from kelp.core.geometry import METERS_PER_DEG_LAT as M
from kelp.core.io import VelocityField
from kelp.core.mesh import build_node_to_elems, build_search, find_nearest_nodes
from kelp.core.particles import ParticleStatus, make_state
from kelp.numerics import varying_kh
from kelp.numerics.diffusion import DiffusionStepArgs, _fill_uniform_kicks, sphere_displace_arrays
from kelp.numerics.integrators import euler_step, rk2_step, rk4_step, split_kicks
from kelp.numerics.side_velocity import apply_side_kicks, locate_cells
from kelp.readers._kh import kh_columns
from tests import test_nemo_cgrid3d
from tests import test_side_diffusion as side
from tests.test_integrators_diffusion import _build_grid_mesh

ALIVE = int(ParticleStatus.ALIVE)
STEPS = {"euler": euler_step, "rk2": rk2_step, "rk4": rk4_step}


def _args(mesh, step_i=0, kh=None, **kw):
    """The arguments of one step with the field ``Kh``, or with the number ``kh``."""
    if kh is None:
        kw = {"var_kh": "Kh", "kh_columns": kh_columns(mesh), **kw}
    return DiffusionStepArgs("hastings1970", kh or 0.0, kh or 0.0, 11, 0, step_i, **kw)


def _node_mesh(xs, ys, levels, depth, hole=None):
    """Triangles on the lattice ``xs`` x ``ys``; ``depth(lon, lat)``; without the elements whose
    centre lies in the box ``hole`` (west, east, south, north)."""
    mesh = _build_grid_mesh(np.asarray(xs, float), np.asarray(ys, float))
    if hole is not None:
        w, e, s, n = hole
        x, y = mesh.elem_center_lon, mesh.elem_center_lat
        keep = ~((x > w) & (x < e) & (y > s) & (y < n))
        mesh.elem_nodes = mesh.elem_nodes[keep]
        mesh.elem_center_lon, mesh.elem_center_lat = x[keep], y[keep]
        mesh.node_to_elems, mesh.node_to_elems_count = build_node_to_elems(
            mesh.nodes_lon.size, mesh.elem_nodes)
        build_search(mesh)
    mesh.sigma = np.asarray(levels, float)
    mesh.depth = np.asarray(depth(mesh.nodes_lon, mesh.nodes_lat), float) * np.ones(mesh.nodes_lon.size)
    return mesh


def _still(mesh, kh=None):
    """Water at rest with the diffusivity ``kh`` (layers, nodes)."""
    k, n = mesh.sigma.size, mesh.nodes_lon.size
    scalars = {} if kh is None else {"scalars": {"Kh": np.asarray(kh, float)}}
    return VelocityField(u=np.zeros((k - 1, mesh.n_elements)), v=np.zeros((k - 1, mesh.n_elements)),
                         eta=np.zeros(n), w=np.zeros((k, n)), **scalars)


def _state(mesh, lon, lat, z):
    state = make_state(*(np.array(a, float) for a in (lon, lat, z)))
    return state.replace(nearest_node=find_nearest_nodes(mesh, state.lon, state.lat))


# ---------------------------------------------------------------------------
# one pair of places, kicked from each to the other
# ---------------------------------------------------------------------------

def _there_and_back(monkeypatch, mesh, vel, a, b, z, **kw):
    """Which of the kicks from ``a`` to ``b`` and from ``b`` to ``a`` (lon, lat) is done.  The drawn
    kicks are replaced; every particle is an own slot, so one refused leaves the other alone."""
    lon, lat = (np.array([a[i], b[i]]) for i in (0, 1))
    c = np.cos(np.deg2rad(0.5 * (a[1] + b[1])))
    dx, dy = (b[0] - a[0]) * c * M, (b[1] - a[1]) * M
    monkeypatch.setattr(varying_kh, "_fill_kicks",
                        lambda k, *rest: (np.array([dx, -dx]), np.array([dy, -dy])))
    start = _state(mesh, lon, lat, np.full(2, z) if np.isscalar(z) else z)
    end = euler_step(start, vel, mesh, 3600.0, 1.0, diffusion=_args(mesh, **kw))
    assert (end.status == ALIVE).all()
    np.testing.assert_array_equal(end.z, start.z)
    moved = np.abs(end.lon - start.lon) > 1e-6          # the step itself rounds
    np.testing.assert_allclose(end.lon[moved], lon[::-1][moved], atol=1e-3)
    np.testing.assert_allclose(end.lat[~moved], start.lat[~moved], atol=1e-9)
    return moved.tolist()


XS, YS, LEV = np.arange(0.0, 2.05, 0.1), np.arange(0.0, 1.05, 0.1), [0.0, 50.0, 100.0, 200.0]
HOLE = (0.85, 1.15, 0.2, 1.1)              # land reaching down from the northern edge


@pytest.mark.parametrize("name,z,want", [
    ("open water", 120.0, [True, True]),
    ("over land", 20.0, [False, False]),
    ("into no mixing", 20.0, [False, False]),
    ("over a sill", 120.0, [True, True]),
    ("onto a shelf", 120.0, [False, True]),
    ("onto a shelf, above its bed", 20.0, [True, True]),
])
def test_a_pair_of_places_on_nodes(monkeypatch, name, z, want):
    """A kick over land, below the bed or to where ``K`` is 0 is not done, whether it
    starts on this side or that; the bed is looked at where the kick ends only.

    Mutants, each red: no look at the line; a line over land looked at from the west only; no look
    at the bed; ``K = 0`` at the end accepted."""
    a, b = (0.72, 0.62), (1.27, 0.63)
    kh = np.full((3, XS.size * YS.size), 100.0)
    east = _node_mesh(XS, YS, LEV, lambda x, y: 0 * x).nodes_lon > 1.15
    if name == "into no mixing":
        kh[:, east] = 0.0
    depth = {"over a sill": lambda x, y: np.where(np.abs(x - 1.0) < 0.12, 50.0, 200.0),
             "onto a shelf": lambda x, y: np.where(x > 1.15, 50.0, 200.0)}.get(
                 name.split(",")[0], lambda x, y: 200.0 + 0 * x)
    mesh = _node_mesh(XS, YS, LEV, depth, hole=HOLE if name == "over land" else None)
    if name == "onto a shelf":              # a particle at this depth cannot start on the shelf
        z = [z, 40.0]
    assert _there_and_back(monkeypatch, mesh, _still(mesh, kh), a, b, z) == want


@pytest.mark.parametrize("name,want", [("open water", [True, True]), ("over land", [False, False]),
                                       ("round a cape", [True, True]), ("into no mixing", [False, False])])
def test_a_pair_of_places_on_cells(monkeypatch, name, want):
    """The same on cell sides: a wall one cell wide between the two places, a cape beside their line,
    a strip without mixing.  Mutants as on nodes."""
    levels = np.full((12, 14), 5)
    levels[0] = levels[-1] = levels[:, 0] = levels[:, -1] = 0
    if name == "over land":
        levels[2:, 7] = 0
    if name == "round a cape":
        levels[7:, 7] = 0
    mesh = side._nemo_mesh(levels)
    kh = np.full((5, mesh.n_elements), 100.0)
    if name == "into no mixing":
        kh[:, mesh.elem_center_lon > mesh.nodes_lon.mean()] = 0.0
    vel = replace(side._at_rest(mesh), scalars={"Kh": kh})
    w, e, s, n = side._rectangle(mesh)
    x, dx, y = 0.5 * (w + e), (e - w) / 12.0, s + 5.4 * (n - s) / 10.0
    assert _there_and_back(monkeypatch, mesh, vel, (x - 1.1 * dx, y), (x + 1.05 * dx, y), 15.0) == want


@pytest.mark.parametrize("kind", ["nodes", "cells"])
def test_a_kick_off_the_mesh_is_not_done(kind):
    """Water to the border of the mesh, on cells an open edge: no particle is lost, those whose draw
    leads out stay where they are.  Mutant: neither the end nor the line looked
    at (they would stand outside)."""
    if kind == "nodes":
        mesh = _node_mesh(XS, YS, LEV, lambda x, y: 200.0 + 0 * x)
        vel, box = _still(mesh, np.full((1, mesh.nodes_lon.size), 20.0)), (0.0, 2.0, 0.0, 1.0)
        rng, d = np.random.default_rng(1), 111.0 / M
        x, y = rng.uniform(0.1, 1.9, 400), rng.uniform(0.1, 0.9, 400)
        x[:100], x[100:200], y[200:300], y[300:] = d, 2.0 - d, d, 1.0 - d
        start = _state(mesh, side._exact(x), y, np.full(400, 5.0))
    else:
        mesh = side._nemo_mesh(np.full((6, 10), 5))
        vel = replace(side._at_rest(mesh), scalars={"Kh": np.full((5, mesh.n_elements), 20.0)})
        start, box = side._at_the_walls(mesh), side._rectangle(mesh)
    end = euler_step(start, vel, mesh, 900.0, 1.0, diffusion=_args(mesh))
    every = np.ones(start.n_particles, bool)
    dx, dy = _fill_uniform_kicks(20.0, 20.0, 900.0, np.uint64(11), np.uint64(0), np.uint64(0), every,
                                 every.size, np.uint64(0))
    lon, lat = sphere_displace_arrays(start.lon, start.lat, dx, dy, every)
    west, east, south, north = box
    out = (lon < west) | (lon > east) | (lat < south) | (lat > north)
    assert out.sum() > 100 and (~out).sum() > 100 and (end.status == ALIVE).all()
    np.testing.assert_array_equal(end.lon, np.where(out, start.lon, lon))
    np.testing.assert_array_equal(end.lat, np.where(out, start.lat, lat))


def test_both_ends_have_the_layers_of_the_end_of_the_step():
    """Moving layers: the interface that lies at 8 m at rest is at 8.8 m at the end of the step.  A
    particle at 8.4 m is in the first layer, which mixes, and not in the second, which does not.
    Mutants, each red: the layers of the start of the step; those at rest."""
    mesh = side._nemo_mesh()
    top = float(mesh.sides.vertical.zw[1])
    kh = np.zeros((mesh.sides.vertical.n_layers, mesh.n_elements))
    kh[0] = 5.0
    one = np.ones(mesh.n_elements)
    vel = replace(side._at_rest(mesh), scalars={"Kh": kh}, stretch=one)
    w, e, s, n = side._rectangle(mesh)
    start = _state(mesh, np.full(50, side._exact(0.5 * (w + e))), np.full(50, 0.5 * (s + n)), np.full(50, 1.05 * top))
    cell, found, _ = locate_cells(mesh, start.lon, start.lat)
    for stretch, moves in ((None, False), (1.1 * one, True)):
        end = apply_side_kicks(start, start, mesh, vel, 900.0, 1.0, _args(mesh), cell, found, stretch)
        assert (end.lon != start.lon).all() == moves == (end.lon != start.lon).any()


# ---------------------------------------------------------------------------
# one number
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("kind", ["nodes", "cells"])
def test_one_number_gives_the_bits_of_uniform(kind, step):
    """In open water with one ``K`` every kick is accepted: the scheme ``uniform``, bit for bit, with
    ``A_z``, whether ``K`` is a number, one value per column or a field on the layers.
    Mutant: another component of the random numbers for the kicks."""
    if kind == "nodes":
        mesh = _node_mesh(XS, YS, LEV, lambda x, y: 200.0 - 40.0 * x)
        vel, columns, layers = _still(mesh), mesh.nodes_lon.size, 3
    else:
        mesh = side._nemo_mesh()
        vel, columns, layers = side._at_rest(mesh), mesh.n_elements, mesh.sides.vertical.n_layers
    rng, n = np.random.default_rng(4), 2000
    box = (0.8, 1.2, 0.4, 0.6) if kind == "nodes" else [
        a + s * 0.03 for a, s in zip(side._rectangle(mesh), (1, -1, 1, -1))]
    start = _state(mesh, rng.uniform(*box[:2], n), rng.uniform(*box[2:], n), rng.uniform(0, 30, n))
    mix = dict(az_enabled=True, az_const=1e-3)
    want = STEPS[step](start, vel, mesh, 900.0, 1.0, diffusion=DiffusionStepArgs(
        "uniform", 20.0, 20.0, 11, 0, 3, **mix))
    assert (want.lon != start.lon).all() and (want.z != start.z).all()
    for field in (None, np.full((1, columns), 20.0), np.full((layers, columns), 20.0)):
        v = vel if field is None else replace(vel, scalars={"Kh": field})
        got = STEPS[step](start, v, mesh, 900.0, 1.0, diffusion=_args(
            mesh, 3, kh=20.0 if field is None else None, **mix))
        for name in ("lon", "lat", "z", "status", "nearest_node"):
            np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)


def test_a_lock_and_the_number_of_threads():
    """``kh_scale`` 0 takes the kick back, on nodes and on cells, inside the step and after it; one thread
    gives the numbers of many.  Mutant: the factor not read by ``split_kicks``."""
    nodes = _node_mesh(XS, YS, LEV, lambda x, y: 200.0 + 0 * x)
    cells = side._nemo_mesh()
    rng, n = np.random.default_rng(7), 5000
    lock = np.arange(n) % 2.0
    terms = SimpleNamespace(lock=SimpleNamespace(kh_scale=lock))
    for mesh, vel, box in ((nodes, _still(nodes, np.full((3, nodes.nodes_lon.size), 50.0)), (0.5, 1.5, 0.3, 0.7)),
                           (cells, replace(side._at_rest(cells), scalars={"Kh": np.full((
                               cells.sides.vertical.n_layers, cells.n_elements), 50.0)}), side._rectangle(cells))):
        start = _state(mesh, side._exact(rng.uniform(*box[:2], n)), rng.uniform(*box[2:], n), np.full(n, 5.0))
        keep = numba.get_num_threads()
        got = []
        for threads in (1, keep):
            numba.set_num_threads(threads)
            got.append(split_kicks(start, start, mesh, 900.0, vel, time_dir=1.0, diffusion=_args(mesh)))
        for name in ("lon", "lat", "nearest_node"):
            np.testing.assert_array_equal(getattr(got[0], name), getattr(got[1], name))
        held = split_kicks(start, start, mesh, 900.0, vel, time_dir=1.0, diffusion=_args(mesh), terms=terms)
        moved = got[1].lon != start.lon
        assert moved.mean() > 0.9
        np.testing.assert_array_equal(held.lon, np.where(lock == 0, start.lon, got[1].lon))


@pytest.mark.parametrize("kind", ["nodes", "cells"])
def test_a_particle_at_the_surface_has_the_first_layer(kind):
    """The step sees floating particles as ``ALIVE`` and may have moved them down: every second one here
    floats, all are at a depth in the second layer, only the first layer mixes.  The floating ones
    are kicked, the others not.  Mutant: the depth at the end of the flow for all."""
    if kind == "nodes":
        mesh = _node_mesh(XS, YS, LEV, lambda x, y: 200.0 + 0 * x)
        vel, columns, depth, at = _still(mesh), mesh.nodes_lon.size, 60.0, (1.03, 0.52)
    else:
        mesh = side._nemo_mesh()
        vel, columns = side._at_rest(mesh), mesh.n_elements
        w, e, s, n = side._rectangle(mesh)
        depth, at = 1.5 * test_nemo_cgrid3d.DZ, (side._exact(0.5 * (w + e)), 0.5 * (s + n))
    kh = np.zeros((vel.u.shape[0], columns))
    kh[0] = 20.0
    start = _state(mesh, np.full(40, at[0]), np.full(40, at[1]), np.full(40, depth))
    floats = np.arange(40) % 2 == 0
    end = split_kicks(start, start, mesh, 900.0, replace(vel, scalars={"Kh": kh}), time_dir=1.0,
                      diffusion=_args(mesh, surfaced=floats))
    np.testing.assert_array_equal(end.lon != start.lon, floats)
