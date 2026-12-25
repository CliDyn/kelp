"""Layers that follow the bottom on the cell sides (``core/side_grid.py:TerrainSides``).

The grids, their files and the reader are those of ``tests/_terrain_case.py``: thicknesses from a
transform with a critical depth, so every column shares out its depth in its own way.  The answers
come from the geometry: transports that are the same over a sill, the volume of every layer, the
place where a grain meets a slope.  Each test names the change of the source (mutant) that turns
it red."""
import re
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr
import yaml

from kelp import readers
from kelp.core.io import VelocityField
from kelp.core.mesh import find_containing_elements, find_nearest_nodes
from kelp.core.particles import ParticleStatus, make_state
from kelp.core.side_grid import SideGrid, TerrainSides, ZLevelSides, check_side_grid
from kelp.engine import capabilities
from kelp.numerics.side_velocity import (interp_side_velocity_3d, module_layer, sample_side_cells,
                                         side_step_3d)
from kelp.readers._sides import (cell_stretch, close_surface, side_stretch, surface_residual,
                                 w_from_side_fluxes)
from kelp.statistics import open_statistics
from kelp.writers import load_trajectories
from tests._resume_helpers import assert_runs_equal, jobs, move_outputs
from tests._shelf_case import kelp
from tests._terrain_case import (DECLARATION, D, M, TerrainReader, grid, layers, mesh_of, on_sides,
                                 write)
from tests.test_statistics_format2_chain import assert_content_equal

ALIVE, SETTLED = int(ParticleStatus.ALIVE), int(ParticleStatus.SETTLED)
K = 5
#: a sill in the middle of a channel of 24 x 6 cells (m)
SILL = np.broadcast_to(100.0 - 60.0 * np.exp(-((np.arange(24) - 11.5) / 4.0) ** 2), (6, 24))


@pytest.fixture(scope="module", autouse=True)
def slope():
    readers.register("slope", DECLARATION)(TerrainReader)
    yield
    del readers._READERS["slope"], readers._DECLARATIONS["slope"]


def _along(flux, g):
    """Speeds (m/s) on the west sides from the transport per metre of width ``flux (K, 1, nx)``."""
    open_u = g.wet & np.roll(g.wet, 1, axis=1)
    return np.where(open_u, flux / g.h_u, 0.0), np.zeros(g.h_u.shape)


def _field(mesh, u, **kw):
    w = kw.pop("w", None)
    return VelocityField(u=u, v=np.empty(0), eta=np.zeros(mesh.n_nodes), uv_layout="side",
                         w=w_from_side_fluxes(u, mesh.sides) if w is None else w, **kw)


def _cells(mesh, lon, lat):
    return find_containing_elements(mesh, lon, lat, find_nearest_nodes(mesh, lon, lat))[0]


# ---------------------------------------------------------------------------
# the type
# ---------------------------------------------------------------------------

def test_the_answers_of_the_type():
    """Mutant: ``level_of`` on the nominal axis."""
    v = TerrainSides(np.array([[1.0, 2.0, 5.0], [3.0, 6.0, 5.0], [4.0, 8.0, 5.0]]), np.ones((3, 4)))
    e, levels = np.array([0, 0, 1, 1, 2, 2]), np.array([3, 3, 3, 3, 3, 0])
    s = np.array([0.5, 2.0, 1.5, 3.25, 0.0, 1.0])
    z = np.array([0.5, 4.0, 5.0, 18.0, 0.0, 5.0])
    np.testing.assert_array_equal(v.depth_of(s, e, levels), z)
    np.testing.assert_array_equal(v.level_of(z, e, levels), s)
    np.testing.assert_array_equal(v.floor(e, levels), [8.0, 8.0, 16.0, 16.0, 15.0, 0.0])
    np.testing.assert_array_equal(v.top(1, slice(3)), [1.0, 2.0, 5.0])
    np.testing.assert_array_equal(v.nominal, [0.0, 2.0, 8.0, 16.0])
    assert (v.n_layers, v.n_sides) == (3, 4)
    wet = np.array([3, 3])
    assert [v.thinnest(0.0, 99.0, wet), v.thinnest(1.5, 7.0, wet), v.thinnest(9.0, 15.0, wet)] == [1.0, 2.0, 8.0]
    with pytest.raises(NotImplementedError, match="A_z needs layers at the same depths"):
        v.common_axis("A_z")


def test_the_level_of_every_depth():
    """The search ends in the right layer for every number of them.  Mutant: one halving less."""
    rng = np.random.default_rng(1)
    for n_layers in (1, 2, 7, 8, 9, 40):
        v = TerrainSides(rng.uniform(0.5, 9.0, (n_layers, 30)), np.ones((n_layers, 1)))
        e, s = rng.integers(0, 30, 2000), rng.uniform(0.0, n_layers + 0.5, 2000)
        z = v.depth_of(s, e, n_layers)
        np.testing.assert_allclose(v.level_of(z, e, n_layers), s, atol=1e-10, err_msg=str(n_layers))


@pytest.mark.parametrize("change,text", [
    (lambda s, v: (s.__class__(**{**vars_of(s), "cell_levels": np.minimum(s.cell_levels, K - 1)}), v),
     "a wet cell has all 5"),
    (lambda s, v: (s, TerrainSides(np.where(np.arange(K)[:, None] == 2, 0.0, v.cell_h), v.side_h)),
     "layer 2 of cell 0 has the thickness 0"),
    (lambda s, v: (s, TerrainSides(v.cell_h, 0.0 * v.side_h)), "an open side is open in all layers"),
    (lambda s, v: (s, TerrainSides(v.cell_h, v.side_h[:, 1:].copy())), "side_h"),
])
def test_a_grid_that_cannot_be_is_refused(change, text):
    mesh, _ = mesh_of(grid(SILL))
    sides, vertical = change(mesh.sides, mesh.sides.vertical)
    with pytest.raises((ValueError, TypeError), match=text):
        check_side_grid(SideGrid(**{**vars_of(sides), "vertical": vertical}), mesh.elem_nodes)


def vars_of(sides):
    return {name: getattr(sides, name) for name in sides.__dataclass_fields__}


# ---------------------------------------------------------------------------
# flat full layers: the bits of z-levels
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("form", ["layer", "layer_linear"])
def test_flat_layers_are_z_levels(form):
    """Layers of the same whole metres everywhere, once as z-levels and once cell by cell."""
    dz = np.array([3.0, 5.0, 8.0, 13.0, 21.0])
    g = grid(np.where(np.random.default_rng(1).random((12, 14)) < 0.1, 0.0, 50.0))
    flat = np.broadcast_to(dz[:, None, None], g.cell_h.shape)
    terrain, ids = mesh_of(g._replace(cell_h=flat, h_u=flat, h_v=flat))
    level, _ = mesh_of(g)
    n_s, n_e = terrain.sides.n_sides, terrain.n_elements
    at_z = ZLevelSides(np.r_[0.0, np.cumsum(dz)], np.full(n_e, dz[-1]), np.full(n_s, -1, np.int32),
                       np.zeros(n_s), "shrunk")
    level.sides = SideGrid(**{**vars_of(terrain.sides), "vertical": at_z})
    level.sigma, level.vertical_coord = at_z.zw, "zlevel"

    rng = np.random.default_rng(2)
    u = np.where(ids.side_levels > 0, rng.normal(0.0, 0.5, (K, n_s)), 0.0)
    J = np.where(terrain.sides.cell_levels > 0, rng.uniform(0.9, 1.1, n_e), 1.0)
    p = 3000
    lon, lat = rng.uniform(D, 15 * D, p), rng.uniform(-6 * D, 6 * D, p)
    z = rng.uniform(0.0, 55.0, p)
    near = find_nearest_nodes(terrain, lon, lat)
    e = find_containing_elements(terrain, lon, lat, near)[0]
    out = []
    for mesh in (terrain, level):
        s = mesh.sides
        w = w_from_side_fluxes(u, s)
        now = _field(mesh, u, w=close_surface(w, s), stretch=J, uv_vertical=form)
        end = side_step_3d(make_state(lon, lat, z), now, mesh, 900.0, 1.0, "rk4", {"stretch_end": J ** 2})
        values = rng.__class__(np.random.PCG64(3)).normal(size=(K, n_e))
        out.append([w, now.w, end.lon, end.lat, end.z, end.status,
                    *interp_side_velocity_3d(lon, lat, z / 10.0, np.ones(p, bool), mesh, now, None, elems=e),
                    *cell_stretch(1.1 * dz[:, None] * np.ones((1, s.n_wet)), s, "r"),
                    side_stretch(J, s, "layer"), side_stretch(J, s, "column"),
                    *module_layer(mesh, lon, lat, z, near, np.ones(p, bool)),
                    sample_side_cells(values, mesh, lon, lat, z),
                    s.vertical.thinnest(4.0, 9.0, s.cell_levels[:s.n_wet])])
    assert np.count_nonzero(out[0][2] != lon) > 0.8 * p
    for a, b in zip(*out):
        np.testing.assert_array_equal(a, b)


# ---------------------------------------------------------------------------
# transports
# ---------------------------------------------------------------------------

def test_uniform_transport_over_a_sill():
    """The same speed at all depths and the same transport in every column: through an interface
    flows what the part of the column above it loses from side to side.
    Mutants: the thickness of the next layer; ``side_h`` with the mean depth of the two columns."""
    g, q = grid(SILL), 2.0
    mesh, ids = mesh_of(g)
    U = np.where(g.h_u.sum(0) > 0, q / g.h_u.sum(0), 0.0)
    w = w_from_side_fluxes(on_sides(np.broadcast_to(U, g.h_u.shape), 0.0 * g.h_v, ids), mesh.sides)
    # the two halves of the thickness of a side by the transform of its two columns
    h = SILL[0]
    above = np.cumsum(layers(h, K, 20.0), axis=0)
    part = (above[:, 1:] + above[:, :-1]) / (h[1:] + h[:-1])
    want = q * (part[:, :-1] - part[:, 1:]) / M                 # cells 1 .. 22 of every row
    j, i = divmod(ids.cells[:mesh.sides.n_wet], g.wet.shape[1])
    inner = (i > 1) & (i < 24)
    assert np.abs(want[:-1]).max() > 1e-6
    np.testing.assert_allclose(w[1:, :mesh.sides.n_wet][:, inner], want[:, i[inner] - 2], rtol=1e-6,
                               atol=1e-16)


def _faces(mesh, u, form="layer"):
    """The three rates (cells per second, layers per second) on the six faces of every layer."""
    n = mesh.sides.n_wet
    corner = mesh.elem_nodes[:n, 0]
    x0, y0 = mesh.nodes_lon[corner], mesh.nodes_lat[corner]
    field, eps = _field(mesh, u, uv_vertical=form), 1e-9
    e = np.tile(np.arange(n), K)
    k = np.repeat(np.arange(K), n)

    def rate(axis, x, y, s):
        lon, lat = np.tile(x0, K) + D * x, np.tile(y0, K) + D * y
        got = interp_side_velocity_3d(lon, lat, k + s, np.ones(k.size, bool), mesh, field, None, elems=e)
        assert got[3].all()
        per = (M * np.cos(np.deg2rad(lat)), M, 1.0)[axis]
        return (got[axis] / per).reshape(K, n)
    return [rate(a, *[(1 - eps if side else eps) if b == a else 0.5 for b in range(3)])
            for a in range(3) for side in (1, 0)]


def test_every_layer_of_every_cell_keeps_its_volume():
    """Any speeds, islands and an uneven bottom: what flows into a layer flows out of it, and
    nothing is gained in a closed basin.
    Mutant: the thickness of the layer below."""
    rng = np.random.default_rng(5)
    h = rng.uniform(20.0, 90.0, (9, 11)) * (rng.random((9, 11)) > 0.15)
    g = grid(h)
    mesh, ids = mesh_of(g)
    u = on_sides(*rng.normal(0.0, 0.3, (2,) + g.h_u.shape), ids)
    east, west, north, south, down, up = _faces(mesh, u)
    gain = (east - west) + (north - south) + (down - up)
    assert np.abs(gain).max() < 1e-7 * np.abs(east).max()
    n = mesh.sides.n_wet
    w = w_from_side_fluxes(u, mesh.sides)
    flows = w[0, :n] * mesh.sides.cell_area[:n]
    assert abs(flows.sum()) < 1e-12 * np.abs(flows).sum()


def test_speeds_on_the_lines_between_the_centres_of_the_layers_of_a_side():
    """At the west side of a cell, ``uv_vertical: linear``: the speed of the side at a centre, the
    weighted mean at an interface, times the thickness of the side over that of the cell.
    Mutant: the thickness of the side in the next layer."""
    g = grid(SILL)
    mesh, ids = mesh_of(g)
    u = on_sides(*np.random.default_rng(9).normal(0.0, 0.3, (2,) + g.h_u.shape), ids)
    e = int(np.flatnonzero(ids.cells == 3 * g.wet.shape[1] + 9)[0])
    side = mesh.sides.cell_sides[e, 0]
    h, speed, cell = g.h_u[:, 3, 9], u[:, side], g.cell_h[:, 3, 9]
    s = np.array([0.2, 0.5, 1.0, 2.5, 3.0, 4.8])
    lines = [speed[0], speed[0], (speed[0] * h[1] + speed[1] * h[0]) / (h[0] + h[1]), speed[2],
             (speed[2] * h[3] + speed[3] * h[2]) / (h[2] + h[3]), speed[4]]
    corner = mesh.elem_nodes[e, 0]
    got = interp_side_velocity_3d(np.full(6, mesh.nodes_lon[corner] + 1e-12),
                                  np.full(6, mesh.nodes_lat[corner] + 0.5 * D), s, np.ones(6, bool), mesh,
                                  _field(mesh, u, uv_vertical="layer_linear"), None, elems=np.full(6, e))[0]
    k = s.astype(int)
    np.testing.assert_allclose(got, lines * h[k] / cell[k], rtol=1e-6)


# ---------------------------------------------------------------------------
# moving layers
# ---------------------------------------------------------------------------

def _tide(h):
    """A closed channel, the same from both ends, whose western half fills from the eastern one:
    ``dJ/dt`` of the cells and the transports that make every layer grow with its column."""
    g = grid(h)
    rate = np.where(g.wet, 2e-5 * np.sign(g.wet.shape[1] / 2 - 1 - np.arange(g.wet.shape[1])), 0.0)
    flux = np.zeros(g.h_u.shape)
    flux[:, :, 1:] = -np.cumsum(g.cell_h * rate * g.wet * M, axis=2)[:, :, :-1]
    return g, rate, flux


def test_layers_that_grow_with_their_column():
    """Nothing passes an interface, and the surface moves as the transports say.
    Mutants: ``close_surface`` with the nominal axis; the layer rule with one thickness for both cells."""
    g, rate, flux = _tide(SILL)
    mesh, ids = mesh_of(g)
    n, s = mesh.sides.n_wet, mesh.sides
    w = w_from_side_fluxes(on_sides(*_along(flux, g), ids), s)
    assert np.abs(w[0]).max() > 1e-4
    assert np.abs(close_surface(w, s)).max() < 1e-15

    J = [np.ones(mesh.n_elements), np.ones(mesh.n_elements)]
    J[1][:n] += 3600.0 * rate.reshape(-1)[ids.cells[:n]]
    residual, motion = surface_residual((w[0], w[0]), J, 3600.0, s)
    assert motion > 1e-4 and residual < 1e-6 * motion

    now = J[1] * s.vertical.cell_h
    got, uneven = cell_stretch(now[:, :n], s, "a record")
    np.testing.assert_allclose(got, J[1], rtol=1e-14)
    assert uneven.max() < 1e-14
    a, b = s.side_cells.T
    both = ~s.closed_sides & (b >= 0)
    thick = s.vertical.side_h * side_stretch(J[1], s, "layer", weights=np.ones(mesh.n_elements))
    np.testing.assert_allclose(thick[:, both], 0.5 * (now[:, a] + now[:, b])[:, both], rtol=1e-14)


# ---------------------------------------------------------------------------
# whole runs
# ---------------------------------------------------------------------------

def _run(folder, seeds, tag="run", *, steps=12, dt=600.0, ext="nc", start=True, **sections):
    np.savetxt(folder / f"{tag}.dat", seeds, fmt="%.17g")
    raw = {"mode": {"Fdrift2D": False, "Fdrift3D": True},
           "numerics": {"dt": dt, "integrator": "rk4", "temporal_interp": True},
           "mesh": {"type": "slope", "meshpath": str(folder / "grid.nc")},
           "data": {"ncinput": str(folder / "data.nc"), "inicloud": f"{tag}.dat",
                    "time_averaging": "instant", "output_path": f"{tag}.{ext}"},
           "time": {"start_date": "2020-01-01T00:00", "n_steps": steps}}
    for name, block in sections.items():
        raw[name] = {**raw.get(name, {}), **block}
    path = folder / f"{tag}.yaml"
    path.write_text(yaml.safe_dump(raw))
    if start:
        ran = kelp("run", path)
        assert ran.code == 0, ran
        return dict(load_trajectories(str(path.with_suffix(f".{ext}"))))
    return path


def _column(x):
    """Depth of the water at the longitudes ``x`` in the channel, cell by cell."""
    return SILL[0][np.clip((np.asarray(x) / D).astype(int) - 1, 0, 23)]


def test_a_neutral_particle_keeps_its_layer_over_a_sill(tmp_path):
    """Each layer carries a transport of its own, the same at every side: a particle stays at its
    part of its layer, its depth follows the bottom, and it takes the time that the layer needs.
    Mutants: the thickness of the neighbour cell; ``level_of`` with the nominal axis."""
    g, flux = grid(SILL), (np.linspace(0.5, 0.3, K) * layers(100.0, K, 20.0))[:, None, None]
    u, v = _along(flux, g)
    write(tmp_path, g, [u, u], [v, v], seconds=86400.0)
    s = np.array([0.4, 1.5, 2.3, 3.6, 4.7])
    x0 = 3.5
    seeds = np.column_stack([np.full(K, x0 * D), np.zeros(K) - 0.5 * D, np.zeros(K)])
    k = s.astype(int)

    def depth(x):
        h = layers(_column(x), K, 20.0)
        return (np.cumsum(h, axis=0) - h)[k, np.arange(K)] + (s - k) * h[k, np.arange(K)]
    seeds[:, 2] = depth(seeds[:, 0])
    steps, dt = 120, 300.0
    got = _run(tmp_path, seeds, steps=steps, dt=dt)
    assert (got["status"] == ALIVE).all()
    z = np.column_stack([seeds[:, 2], got["z"]])
    x = np.column_stack([seeds[:, 0], got["lon"]])
    want = np.stack([depth(x[:, t]) for t in range(steps + 1)], axis=1)
    np.testing.assert_allclose(z, want, atol=1e-6)
    assert np.ptp(z, axis=1).min() > 0.5
    # the way of every particle: each cell takes its thickness over the transport
    h = layers(SILL[0], K, 20.0)[k]
    done = np.concatenate([np.zeros((K, 1)), np.cumsum(h * M, axis=1)], axis=1) / flux[k, :, 0]
    edges = np.arange(1, 26)
    for p in range(K):
        t = np.interp(x[p] / D, edges, done[p])
        np.testing.assert_allclose(t - t[0], dt * np.arange(steps + 1), atol=0.02 * dt * steps)


def test_a_horizon_counts_what_the_depth_does(tmp_path):
    """Particles in their layers over half a sill: up minus down is what the depths say."""
    g, flux = grid(SILL), 0.5 * layers(100.0, K, 20.0)[:, None, None]
    u, v = _along(flux, g)
    write(tmp_path, g, [u, u], [v, v], seconds=86400.0)
    rng = np.random.default_rng(8)
    x = rng.uniform(2.0, 10.0, 400) * D
    seeds = np.column_stack([x, rng.uniform(-2.0, 2.0, 400) * D, rng.uniform(0.02, 0.98, 400) * _column(x)])
    got = _run(tmp_path, seeds, steps=60, dt=200.0, statistics={"items": [
        {"name": "level", "type": "horizon_crossings", "depth": 30.0, "by": ["direction"]}]})
    assert (got["status"] == ALIVE).all()
    # the part of the column above a particle of the hand, from its layer
    at = np.cumsum(layers(_column(x), K, 20.0), axis=0)
    k = (seeds[:, 2] >= at).sum(axis=0)
    rows = np.arange(400)
    start = np.vstack([np.zeros(400), at])
    zeta = (seeds[:, 2] - start[k, rows]) / (start[k + 1, rows] - start[k, rows])
    end = np.vstack([np.zeros(400), np.cumsum(layers(_column(got["lon"][:, -1]), K, 20.0), axis=0)])
    z_end = end[k, rows] + zeta * (end[k + 1, rows] - end[k, rows])
    down, up = open_statistics(str(tmp_path / "run_stats.zarr")).items["level"]["count"].values
    net = int((z_end > 30.0).sum()) - int((seeds[:, 2] > 30.0).sum())
    assert abs(net) > 20
    assert down - up == net


def test_a_grain_settles_where_the_slope_meets_it(tmp_path, monkeypatch):
    """Layers that are the same parts of every column and a transport that is spread evenly over
    the depth: a grain sinks through the part ``w / q`` of the column on every metre of its way, so it
    meets the bed ``(1 - z/H) q / w`` metres from its start whatever the slope, after the time
    ``sum(H dx) / q``.  Mutant: the bed of the nominal axis."""
    monkeypatch.setattr(capabilities, "ROWS",
                        tuple(r for r in capabilities.ROWS if r.row_id != "side_terrain"))
    g, q, w_sink = grid(SILL, hc=0.0), 40.0, 0.004
    u, v = _along(q * g.h_u / np.maximum(g.h_u.sum(0), 1e-9), g)
    write(tmp_path, g, [u, u], [v, v], seconds=5 * 86400.0)
    part = np.array([0.2, 0.5, 0.8])
    x0 = np.array([3.2, 5.5, 8.1])
    seeds = np.column_stack([x0 * D, np.full(3, -0.5 * D), part * _column(x0 * D)])
    dt = 30.0
    got = _run(tmp_path, seeds, steps=1000, dt=dt, modules={"buoyancy": {
        "w_sink": {"source": "constant", "value": w_sink}, "surface_outcome": "clamp_alive",
        "bed_outcome": "to_settled"}})
    assert (got["status"][:, -1] == SETTLED).all()
    way = (1.0 - part) * q / w_sink
    speed = q / _column(got["lon"][:, -1])
    np.testing.assert_array_less(np.abs((got["lon"][:, -1] - x0 * D) * M / D - way), 2.0 * speed * dt + 5.0)
    np.testing.assert_allclose(got["z"][:, -1], _column(got["lon"][:, -1]), atol=0.01)
    edges = np.r_[0.0, np.cumsum(SILL[0] * M / q)]
    want = np.interp(x0 + way / M, np.arange(1, 26), edges) - np.interp(x0, np.arange(1, 26), edges)
    steps = (got["status"] == ALIVE).sum(axis=1)
    np.testing.assert_array_less(np.abs(steps * dt - want), 3.0 * dt + 0.01 * want)


def test_a_particle_rides_on_moving_layers(tmp_path):
    """Water that fills one half of the channel lifts the surface; a particle keeps its place in its
    layer and its depth below the surface grows with the column.
    Mutant: the depth of the end with the ``J`` of the start."""
    g, rate, flux = _tide(SILL)
    u, v = _along(flux, g)
    J = np.stack([1.0 + rate * t for t in (0.0, 3600.0, 7200.0)])
    open_u = g.wet & np.roll(g.wet, 1, axis=1)
    cells = g.cell_h[None] * J[:, None]
    now = np.ones((3,) + g.h_u.shape)
    now[..., 1:] = 0.5 * (cells[..., 1:] + cells[..., :-1])
    speeds = np.where(open_u, flux / now, 0.0)
    write(tmp_path, g, speeds, 0.0 * speeds, stretch=J)
    seeds = np.array([[2.5 * D, 0.0, 20.0], [9.5 * D, 0.0, 30.0], [20.5 * D, 0.0, 60.0]])
    got = _run(tmp_path, seeds, steps=12)
    assert (got["status"] == ALIVE).all()
    top = [np.r_[0.0, np.cumsum(layers(h, K, 20.0))] for h in _column(seeds[:, 0])]
    end = [np.r_[0.0, np.cumsum(layers(h, K, 20.0))] for h in _column(got["lon"][:, -1])]
    last = 1.0 + 7200.0 * 2e-5 * np.where(got["lon"][:, -1] < 13 * D, 1.0, -1.0)
    want = [np.interp(np.interp(z, a, np.arange(K + 1)), np.arange(K + 1), b) * j
            for z, a, b, j in zip(seeds[:, 2], top, end, last)]
    np.testing.assert_allclose(got["z"][:, -1], want, rtol=1e-6)


@pytest.fixture(scope="module")
def basin(tmp_path_factory):
    """Uneven bottom, islands and speeds of another kind at each of three records."""
    folder, rng = tmp_path_factory.mktemp("basin"), np.random.default_rng(12)
    h = rng.uniform(30.0, 90.0, (10, 12)) * (rng.random((10, 12)) > 0.08)
    g = grid(h)
    u, v = rng.normal(0.0, 0.3, (2, 3) + g.h_u.shape)
    J = np.where(g.wet, rng.uniform(0.95, 1.05, (3,) + g.wet.shape), 1.0)
    mark = np.broadcast_to(np.arange(float(K))[:, None, None], u.shape)
    write(folder, g, u, v, stretch=J, mark=mark)
    n = 200
    seeds = np.column_stack([rng.uniform(1.2, 12.8, n) * D, rng.uniform(-5.0, 4.0, n) * D,
                             rng.uniform(0.0, 40.0, n)])
    return folder, seeds


FULL = {"mode": {"sample_vars": ["mark"], "uv_vertical": "linear", "track_failure_reason": True},
        "numerics": {"diffusion": {"enabled": True, "scheme": "uniform", "kh_zonal": 2.0,
                                   "kh_meridional": 2.0, "seed": 3, "az_enabled": True,
                                   "az_const": 1e-3, "az_dt_sub_max": 60.0}},
        "statistics": {"items": [{"name": "level", "type": "horizon_crossings", "depth": 15.0,
                                  "by": ["direction"], "log": True}]}}


def test_a_run_cut_read_ahead_and_from_the_shared_cache(basin):
    """Both kicks, speeds linear in depth, a sampled field and statistics: the same bytes from one
    job, from three, with records read ahead and from the shared cache; float32 stays close."""
    folder, seeds = basin
    path = _run(folder, seeds, "out", ext="zarr", start=False, steps=11, **FULL)
    assert jobs(path, ()) == [0]
    whole = folder / "whole"
    move_outputs(folder, whole)
    assert jobs(path, (2, 7)) == [75, 75, 0]
    assert_runs_equal(folder, whole)
    move_outputs(folder, folder / "cut")

    want = dict(load_trajectories(str(whole / "out.zarr")))
    assert (np.abs(np.diff(want["z"], axis=1)) > 0).any(axis=1).mean() > 0.8
    ahead = {"prefetch_size": 3, "prefetch_background": True}
    cache = {**ahead, "shared_fields_dir": str(folder / "cache"), "shared_fields_generation": "one"}
    for tag, more in (("ahead", ahead), ("fills", cache), ("takes", cache)):
        got = _run(folder, seeds, tag, steps=11, **{**FULL, "numerics": {**FULL["numerics"], **more}})
        for name in want:
            np.testing.assert_array_equal(got[name], want[name], err_msg=name)
        assert_content_equal(folder / f"{tag}_stats.zarr", whole / "out_stats.zarr")
    single = _run(folder, seeds, "single", steps=11, **{
        **FULL, "numerics": {**FULL["numerics"], "velocity_float32": True}})
    np.testing.assert_allclose(single["lon"], want["lon"], atol=1e-4)


def test_kicks_leave_a_mixed_basin_mixed(tmp_path):
    """Still water over a slope, filled evenly: after horizontal and vertical kicks every column
    holds its share of the volume and every tenth of its depth a tenth of the particles."""
    h = np.broadcast_to(np.linspace(20.0, 60.0, 8), (4, 8))
    g = grid(h)
    zero = np.zeros((2,) + g.h_u.shape)
    write(tmp_path, g, zero, zero, seconds=86400.0)
    rng, n = np.random.default_rng(6), 40000
    j, i = divmod(rng.choice(32, n, p=(h / h.sum()).ravel()), 8)
    part = rng.random(n)
    lat0 = -D * g.wet.shape[0] / 2
    seeds = np.column_stack([(1 + i + rng.random(n)) * D, lat0 + (1 + j + rng.random(n)) * D, part * h[0, i]])
    got = _run(tmp_path, seeds, steps=40, numerics={"diffusion": {
        "enabled": True, "scheme": "uniform", "kh_zonal": 40.0, "kh_meridional": 40.0, "seed": 1,
        "az_enabled": True, "az_const": 5e-3, "az_dt_sub_max": 60.0}})
    assert (got["status"][:, -1] == ALIVE).all()
    column = (got["lon"][:, -1] / D).astype(int) - 1
    assert (column != i).mean() > 0.3
    share = np.bincount(column, minlength=8) / n
    want = h[0] / h[0].sum()
    np.testing.assert_array_less(np.abs(share - want), 4.5 * np.sqrt(want / n))
    tenths = np.histogram(got["z"][:, -1] / h[0, column], bins=10, range=(0, 1))[0] / n
    np.testing.assert_array_less(np.abs(tenths - 0.1), 4.5 * np.sqrt(0.09 / n))


# ---------------------------------------------------------------------------
# what is refused
# ---------------------------------------------------------------------------

AZ = {"enabled": True, "scheme": "uniform", "az_enabled": True}


@pytest.mark.parametrize("sections,text", [
    ({"numerics": {"diffusion": {**AZ, "var_az": "akt"}}}, "var_az 'akt' on layers that follow the bottom"),
    ({"mode": {"Fdrift2D": True, "Fdrift3D": False, "sigma_layer": 2}}, "sigma_layer and mode.sigma_mean on"),
    ({"mode": {"Fdrift2D": True, "Fdrift3D": False, "sigma_mean": True}}, "sigma_layer and mode.sigma_mean on"),
    ({"mode": {"max_levels": 3}}, "max_levels 3 in 3-D"),
    ({"modules": {"buoyancy": {"w_sink": {"source": "constant", "value": 0.01},
                                "surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}}},
     "no physics module runs on layers that follow the bottom"),
])
def test_refused_before_any_output(basin, sections, text):
    folder, seeds = basin
    path = _run(folder, seeds[:3], "no", start=False, steps=2, **sections)
    with pytest.raises((ValueError, NotImplementedError), match=text):
        kelp("run", path)
    told = kelp("info", path)
    assert told.code != 0 and re.search(text, told.out + told.err), told
    assert not (folder / "no.nc").exists()


def test_a_reader_that_does_not_say_so_is_refused(basin, monkeypatch):
    """The capability table is asked before the mesh is there, so the declaration has to be right."""
    folder, seeds = basin
    monkeypatch.setitem(readers._DECLARATIONS, "slope",
                        DECLARATION.__class__(velocity_layout=lambda options: "side"))
    path = _run(folder, seeds[:3], "no", start=False, steps=2)
    with pytest.raises(ValueError, match="the reader's declaration says 'z_level'"):
        kelp("run", path)


def test_a_two_dimensional_run_reads_the_speeds_of_the_top_layer(basin):
    """The first step is ``u dt`` of the top layer, whatever the thickness of the sides.
    Mutant: the thicknesses given to the 2-D kernel."""
    folder, seeds = basin
    got = _run(folder, seeds[:, :2], "flat", steps=1, dt=1.0, mode={"Fdrift2D": True, "Fdrift3D": False})
    mesh = TerrainReader.load_mesh(SimpleNamespace(meshpath=folder / "grid.nc"))
    with xr.open_dataset(folder / "data.nc") as ds:
        u = on_sides(ds["U"].values[0], ds["V"].values[0], mesh.reader_data)[0]
    e = _cells(mesh, seeds[:, 0], seeds[:, 1])
    x = (seeds[:, 0] - mesh.nodes_lon[mesh.elem_nodes[e, 0]]) / D
    west, east = u[mesh.sides.cell_sides[e, :2]].T
    want = ((1.0 - x) * west + x * east)
    wet = mesh.sides.cell_levels[e] > 0
    assert np.abs(want[wet]).max() > 0.5
    np.testing.assert_allclose((got["lon"][wet, 0] - seeds[wet, 0]) * 111120.0, want[wet], atol=1e-3)
