"""Averages over a depth of fields on the levels: straight lines from level to level.

The levels lie at 0, 10, 25, 50, 100, 200 and 400 m.  The reference integrates ``np.interp`` on a
fine grid; the value of the last wet level holds down to the bed, and below it the water is at rest.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from kelp.core.io import VelocityField
from kelp.core.mesh import find_nearest_nodes
from kelp.numerics.column_mean import column_scalar_mean, column_table, column_uv
from kelp.numerics.interpolate import interp_barycentric
from kelp.core.particles import ParticleState
from kelp.readers import _apply_max_levels
from tests.test_column_mean import Z, _mesh, _points, _six

U = np.array([0.30, 0.25, 0.20, 0.10, 0.05, 0.02, 0.01])
T = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5, -1.0])


def _levels_mesh(bed=400.0, last=None):
    mesh = _mesh(bed)
    if last is not None:
        mesh.metadata["uv_data_last"] = np.full(mesh.n_nodes, last, np.int32)
    return mesh


def _reference(f, depth, last, bed=np.inf, n=200_000):
    """Mean over ``[0, depth]`` of the line through the values up to ``last``, 0 below ``bed``."""
    z = (np.arange(n) + 0.5) * depth / n
    return np.where(z <= bed, np.interp(z, Z[:last + 1], f[:last + 1]), 0.0).mean()


def _uv(mesh, depth, *, at_depth=False, n_levels=7):
    lon, lat = _points(4)
    u = np.repeat(U[:n_levels, None], mesh.n_nodes, axis=1)
    top, _, anomaly, other, ok = column_uv(
        mesh, column_table(mesh, "node", n_levels, placement="level"), "node", _six(u, -u), 0.0, 0.0,
        lon, lat, np.full(4, float(depth)), np.ones(4, bool), at_depth=at_depth)
    np.testing.assert_array_equal(ok, 1.0)
    np.testing.assert_allclose(other, -anomaly, atol=1e-15)
    np.testing.assert_allclose(top, U[0], atol=1e-14)
    return top + anomaly


@pytest.mark.parametrize("depth", [4.0, 25.0, 70.0, 250.0])
def test_mean_of_the_line(depth):
    """Mutant: the value of a level taken for the whole layer below it -> red."""
    np.testing.assert_allclose(_uv(_levels_mesh(), depth), _reference(U, depth, 6), rtol=1e-8)


def test_last_wet_level_holds_to_the_bed_and_water_below_it_is_at_rest():
    """The last wet level at 50 m, the bed at 60 m, the keel at 80 m."""
    np.testing.assert_allclose(_uv(_levels_mesh(60.0, last=3), 80.0), _reference(U, 80.0, 3, 60.0),
                               rtol=1e-5)


def test_velocity_at_a_depth_is_that_of_the_step():
    """The same line as the step's own interpolation, and below the last wet level its value."""
    mesh = _levels_mesh(260.0, last=5)
    lon, lat = _points(4)
    vel = VelocityField(eta=np.zeros(mesh.n_nodes), u=np.repeat(U[:, None], mesh.n_nodes, axis=1),
                        v=np.zeros((7, mesh.n_nodes)), w=np.zeros((7, mesh.n_nodes)),
                        uv_layout="node", uv_vertical="level")
    nodes = find_nearest_nodes(mesh, lon, lat)
    for depth in (7.0, 70.0, 199.0, 230.0):
        state = ParticleState(lon=lon, lat=lat, z=np.full(4, depth), status=np.ones(4, np.int32),
                              nearest_node=nodes)
        step = interp_barycentric(state, mesh, vel, nodes)[0]
        np.testing.assert_allclose(_uv(mesh, depth, at_depth=True), step, rtol=1e-12)
    np.testing.assert_allclose(_uv(mesh, np.inf, at_depth=True), U[5], rtol=1e-12)


def test_levels_cut():
    """``mode.max_levels``: a column that goes on below the levels read ends at the last of them."""
    mesh = _levels_mesh()
    _apply_max_levels(mesh, SimpleNamespace(max_levels=5, Fdrift3D=True), False)
    assert mesh.sigma.size == 5
    np.testing.assert_allclose(_uv(mesh, 120.0, n_levels=5), _reference(U, 120.0, 4, 100.0), rtol=1e-5)


def _scalar(mesh, depth, **kw):
    lon, lat = _points(4)
    x = np.repeat(T[:, None], mesh.n_nodes, axis=1)
    value, ok = column_scalar_mean(mesh, column_table(mesh, "node", 7, placement="level"), x, x, 0.0,
                                   lon, lat, np.full(4, float(depth)), np.ones(4, bool),
                                   method="barycentric", **kw)
    np.testing.assert_array_equal(ok, 1.0)
    return value


@pytest.mark.parametrize("depth, last", [(70.0, 6), (120.0, 3)])
def test_scalar_mean_of_the_line(depth, last):
    """Below the last wet level its value goes on."""
    np.testing.assert_allclose(_scalar(_levels_mesh(Z[last], last=last), depth),
                               _reference(T, depth, last), rtol=1e-8)


def test_quadratic_is_formed_on_the_levels():
    f = np.maximum(0.5 * T + 0.1 * T ** 2, 0.0)
    np.testing.assert_allclose(_scalar(_levels_mesh(), 300.0, params=(0.5, 0.1)),
                               _reference(f, 300.0, 6), rtol=1e-8)


def test_scalar_without_a_depth():
    np.testing.assert_array_equal(_scalar(_levels_mesh(), 0.0), T[0])


def test_levels_on_elements_are_refused():
    with pytest.raises(ValueError, match="level"):
        column_table(_levels_mesh(), "element", 7, placement="level")
