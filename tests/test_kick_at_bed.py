"""The horizontal kick of a 3-D random walk is made at constant depth; one that would end below
the bed of the column at its end is refused, and the particle stays where the flow left it.

Node and element meshes: z-levels (triangles, HEALPix dual) and sigma.  The same rule on
meshes with velocities on the cell sides: ``test_side_diffusion.py``.  Water that fills a
closed basin evenly stays even only with this rule: a particle put on the shallower bed, or one that
keeps its fraction of the column, does not come back to its depth with the kick back.
"""
from __future__ import annotations

import dataclasses
import functools

import numpy as np
import pytest

from kelp.core.geometry import METERS_PER_DEG_LAT
from kelp.core.io import VelocityField
from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus, make_state
from kelp.numerics.diffusion import (DiffusionStepArgs, _fill_uniform_kicks,
                                     sphere_displace_arrays)
from kelp.numerics.integrators import euler_step, rk2_step, rk4_step
from kelp.numerics.vertical_sigma import sigma_column_height

from tests.test_integrators_diffusion import _build_grid_mesh

STEPS = {"euler": euler_step, "rk2": rk2_step, "rk4": rk4_step}
Z0B = 0.1
KM = 1000.0 / METERS_PER_DEG_LAT


def _valley(kind, *, deep=200.0, shallow=20.0, spacing=1.0, nx=21, ny=11):
    """A basin of ``nx`` x ``ny`` nodes ``spacing`` km apart at the equator, ``deep`` along its
    middle and ``shallow`` at both ends in x."""
    x = (np.arange(nx) - nx // 2) * spacing * KM
    mesh = _build_grid_mesh(x, (np.arange(ny) - ny // 2) * spacing * KM)
    mesh.depth = deep + (shallow - deep) * np.abs(mesh.nodes_lon) / x[-1]
    if kind == "sigma":
        mesh.sigma, mesh.vertical_coord = np.linspace(1.0, 0.0, 11), "sigma"
    else:
        mesh.sigma = np.linspace(0.0, deep, 11)
    return mesh


def _healpix():
    """Pixels 200 km wide within 15 degrees of the equator, 60 degrees of longitude."""
    hp = pytest.importorskip("healpy")
    from kelp.readers.healpix import build_healpix_dual_mesh
    lon, lat = hp.pix2ang(32, np.arange(12 * 32 ** 2), nest=True, lonlat=True)
    lon = (lon + 180.0) % 360.0 - 180.0
    return build_healpix_dual_mesh(
        32, wet_mask=(np.abs(lon) < 30.0) & (np.abs(lat) < 15.0),
        depth=200.0 - 6.0 * np.abs(lon), z_levels=np.linspace(0.0, 200.0, 11))


def _velocity(mesh, u=0.0, v=0.0):
    k, e, n = mesh.sigma.size, mesh.n_elements, mesh.n_nodes
    return VelocityField(u=np.full((k - 1, e), u), v=np.full((k - 1, e), v), eta=np.zeros(n),
                         w=np.zeros((k, n)))


def _bed(mesh, lon, lat, nearest=None):
    """The bed of the column at the points."""
    nn = find_nearest_nodes(mesh, lon, lat) if nearest is None else nearest
    if mesh.vertical_coord != "sigma":
        return mesh.depth[nn]
    return sigma_column_height(mesh, lon, lat, nn, np.zeros(mesh.n_nodes),
                               np.ones(lon.size, dtype=bool), method="leastsq") - Z0B


def _even(mesh, n, seed):
    """``n`` particles evenly in the water of ``mesh``."""
    rng = np.random.default_rng(seed)
    lon0, lon1 = mesh.nodes_lon.min(), mesh.nodes_lon.max()
    lat0, lat1 = mesh.nodes_lat.min(), mesh.nodes_lat.max()
    m = 6 * n
    lon = rng.uniform(lon0, lon1, m)
    lat = np.degrees(np.arcsin(rng.uniform(*np.sin(np.radians([lat0, lat1])), m)))
    z = rng.uniform(0.0, mesh.depth.max(), m)
    nn = find_nearest_nodes(mesh, lon, lat)
    wet = find_containing_elements(mesh, lon, lat, nn)[1] & (z <= _bed(mesh, lon, lat, nn))
    i = np.flatnonzero(wet)[:n]
    assert i.size == n
    return make_state(lon[i], lat[i], z[i]).replace(nearest_node=nn[i])


def _walk(state, mesh, step, n_steps, dt, kh, az=0.0):
    """``n_steps`` steps without a flow in the closed basin: a kick off the mesh, which ends a
    particle where the step began, is one that was not made."""
    vel = _velocity(mesh)
    for k in range(n_steps):
        state = STEPS[step](state, vel, mesh, dt, 1.0, diffusion=DiffusionStepArgs(
            scheme="uniform", kh_x=kh, kh_y=kh, seed=5, real_id=0, step_i=k,
            az_enabled=az > 0.0, az_const=az),
            uv_interp="leastsq" if step == "euler" else "barycentric")
        state = state.replace(status=np.full(state.n_particles, ParticleStatus.ALIVE,
                                             dtype=state.status.dtype))
    return state


@pytest.mark.parametrize("kind,step", [("zlevel", "euler"), ("zlevel", "rk4"),
                                       ("sigma", "euler"), ("sigma", "rk2")])
def test_a_kick_keeps_the_depth(kind, step):
    """A valley with slopes, no flow and no ``A_z``, 60 kicks of 850 m: every particle still has
    its depth, and none is below the bed.  Mutants, each red: the particle put on the shallower
    bed; its fraction of the column kept."""
    mesh = _valley(kind)
    start = _even(mesh, 4000, 1)
    end = _walk(start, mesh, step, 60, 3600.0, 100.0)
    if kind == "zlevel":
        np.testing.assert_array_equal(end.z, start.z)
    else:                               # the step itself forms (z / H) * H
        np.testing.assert_allclose(end.z, start.z, rtol=0, atol=1e-8)
    assert np.all(end.z <= _bed(mesh, end.lon, end.lat) + 1e-9)
    assert np.hypot(end.lon - start.lon, end.lat - start.lat).mean() > 2.0 * KM


def _chi2(mesh, state, n_lon, n_z):
    """Chi-square per degree of freedom of the particles against the volume of the water in
    ``n_lon`` strips and ``n_z`` depth classes."""
    lons, zs = (np.linspace(a, b, n + 1) for a, b, n in (
        (mesh.nodes_lon.min(), mesh.nodes_lon.max(), n_lon), (0.0, mesh.depth.max(), n_z)))
    x = np.linspace(lons[0], lons[-1], 601)
    y = np.linspace(mesh.nodes_lat.min(), mesh.nodes_lat.max(), 151)
    lon, lat = (a.ravel() for a in np.meshgrid((x[1:] + x[:-1]) / 2, (y[1:] + y[:-1]) / 2))
    nn = find_nearest_nodes(mesh, lon, lat)
    bed = np.where(find_containing_elements(mesh, lon, lat, nn)[1], _bed(mesh, lon, lat, nn), 0.0)
    strip = np.clip(np.searchsorted(lons, lon) - 1, 0, n_lon - 1)
    volume = np.array([np.bincount(strip, np.cos(np.radians(lat)) * np.clip(bed - a, 0.0, b - a),
                                   n_lon) for a, b in zip(zs[:-1], zs[1:])])
    count = np.histogram2d(state.z, state.lon, (zs, lons))[0]
    want = volume / volume.sum() * state.n_particles
    use = want > 20.0
    assert count[~use].sum() < 0.01 * state.n_particles
    return ((count - want)[use] ** 2 / want[use]).sum() / (use.sum() - 1), int(use.sum())


@pytest.mark.parametrize("kind,dt,kh", [("zlevel", 10800.0, 100.0), ("sigma", 10800.0, 100.0),
                                        ("healpix", 86400.0, 8e4)])
def test_even_water_stays_even(kind, dt, kh):
    """A closed basin with sloping bed, filled evenly, 80 steps with ``K_h`` and ``A_z``: the
    particles stay even over strips and depth classes, against the volume of the water in each.
    Chi-square per degree of freedom is 1 with a standard deviation of ``sqrt(2 / bins)``, 0.15.
    Mutants, each far above: the particle put on the shallower bed; its fraction of the column
    kept."""
    mesh = _healpix() if kind == "healpix" else _valley(kind)
    start = _even(mesh, 20_000, 2)
    end = _walk(start, mesh, "euler", 80, dt, kh, az=0.01)
    before, bins = _chi2(mesh, start, 12, 10)
    after, _ = _chi2(mesh, end, 12, 10)
    noise = np.sqrt(2.0 / bins)
    print(f"{kind}: chi2 {before:.2f} -> {after:.2f}, {bins} bins, noise {noise:.2f}")
    assert bins > 60
    assert abs(before - 1.0) < 4 * noise
    assert abs(after - 1.0) < 4 * noise


@pytest.mark.parametrize("walk", [False, True], ids=["nearest", "edge_walk"])
@pytest.mark.parametrize("kind", ["zlevel", "sigma"])
def test_a_refused_kick_leaves_the_end_of_the_flow(kind, walk):
    """One step in a current: a particle whose draw ends below the bed there has every array of
    the step without diffusion, bit for bit; any other is where its draw puts it, at the same
    depth, bit for bit.  Mutants, each red: a refused particle back at the start of the step; its
    nearest node or its element that of the kick; the bed of where the kick began."""
    mesh = _valley(kind)
    start = _even(mesh, 40_000, 3)
    inner = (np.abs(start.lon) < 5 * KM) & (np.abs(start.lat) < 1.0 * KM)
    start = make_state(start.lon[inner], start.lat[inner], start.z[inner]).replace(
        nearest_node=start.nearest_node[inner],
        failure_reason=np.zeros(inner.sum(), dtype=np.int8))
    if walk:
        start = start.replace(elem=find_containing_elements(
            mesh, start.lon, start.lat, start.nearest_node)[0].astype(np.int32))
    vel, dt = _velocity(mesh, 0.2, 0.1), 3600.0
    args = DiffusionStepArgs(scheme="uniform", kh_x=100.0, kh_y=100.0, seed=7, real_id=0, step_i=3)
    flow = euler_step(start, vel, mesh, dt, 1.0)
    end = euler_step(start, vel, mesh, dt, 1.0, diffusion=args)
    alive = np.ones(flow.n_particles, dtype=bool)
    dx, dy = _fill_uniform_kicks(100.0, 100.0, dt, np.uint64(7), np.uint64(0), np.uint64(3),
                                 alive, alive.size, np.uint64(0))
    lon, lat = sphere_displace_arrays(flow.lon, flow.lat, dx, dy, alive)
    nn = find_nearest_nodes(mesh, lon, lat)
    elem, inside = find_containing_elements(mesh, lon, lat, nn)
    assert inside.all() and (flow.status == ParticleStatus.ALIVE).all()
    done = flow.z <= _bed(mesh, lon, lat, nn)
    assert done.sum() > 100 and (~done).sum() > 100
    assert np.all(flow.lon - start.lon > 0.5 * KM)
    want = {"lon": lon, "lat": lat, "z": flow.z, "nearest_node": nn, "status": flow.status,
            "failure_reason": flow.failure_reason, "u": flow.u, "v": flow.v, "w": flow.w}
    if walk:
        want["elem"] = elem
    for name, kicked in want.items():
        np.testing.assert_array_equal(getattr(end, name)[~done], getattr(flow, name)[~done],
                                      err_msg=f"{name}, refused")
        np.testing.assert_array_equal(getattr(end, name)[done], kicked[done],
                                      err_msg=f"{name}, kicked")


@pytest.mark.parametrize("step", list(STEPS))
@pytest.mark.parametrize("kind", ["zlevel", "sigma"])
def test_a_slick_is_kicked_at_the_surface(kind, step):
    """``SURFACED`` particles over a slope from 100 m to 10 m: water that sinks 54 m in the step
    does not take them along, so their kicks are those over water at rest, bit for bit, and none is
    refused.  The step function sees them as ``ALIVE`` (``_step_mobile``).  Mutant: the bed looked at
    in the depth that ``w`` of the step gives -> red."""
    from kelp.tracking import _step_mobile
    mesh = _valley(kind, deep=100.0, shallow=10.0)
    rng = np.random.default_rng(4)
    lon, lat = rng.uniform(-9.0 * KM, 9.0 * KM, 1000), rng.uniform(-2.0 * KM, 2.0 * KM, 1000)
    start = make_state(lon, lat, np.zeros(1000)).replace(
        nearest_node=find_nearest_nodes(mesh, lon, lat),
        status=np.full(1000, ParticleStatus.SURFACED, dtype=np.int8))
    args = DiffusionStepArgs(scheme="uniform", kh_x=100.0, kh_y=100.0, seed=7, real_id=0, step_i=1)
    still, sinking = _velocity(mesh), _velocity(mesh)
    sinking = dataclasses.replace(sinking, w=np.full_like(sinking.w, 0.015))
    want, got = (_step_mobile(STEPS[step], start, vel, mesh, 3600.0, 1.0, diffusion=args)
                 for vel in (still, sinking))
    on = want.status == ParticleStatus.SURFACED
    assert on.sum() > 900 and np.all(want.lon[on] != start.lon[on])
    for name in ("lon", "lat", "z", "status", "nearest_node"):
        np.testing.assert_array_equal(getattr(got, name), getattr(want, name), err_msg=name)


@pytest.mark.parametrize("w_interp", ["nearest", "leastsq", "barycentric", "idw"])
@pytest.mark.parametrize("depth", [37.3, 5432.1])
def test_a_particle_on_a_flat_sigma_bed_is_kicked(depth, w_interp):
    """The height of the water over a flat bed is interpolated with a rounding error, other at
    every point: a particle that lies on the bed is not held by that.  Mutant: a comparison
    without room for the rounding -> red with ``leastsq``, ``barycentric`` and ``idw``."""
    mesh = _valley("sigma", deep=depth, shallow=depth)
    start = _even(mesh, 2000, 4)
    start = start.replace(z=np.full(start.n_particles, depth - Z0B))
    step = functools.partial(euler_step, start, _velocity(mesh), mesh, 3600.0, 1.0,
                             w_interp=w_interp)
    flow = step()                       # not the start: the step rounds a longitude
    end = step(diffusion=DiffusionStepArgs(scheme="uniform", kh_x=10.0, kh_y=10.0, seed=5,
                                           real_id=0, step_i=0))
    alive = end.status == ParticleStatus.ALIVE
    assert alive.sum() > 1500
    assert np.all(end.lon[alive] != flow.lon[alive])
    np.testing.assert_allclose(end.z[alive], depth - Z0B, rtol=1e-12)
