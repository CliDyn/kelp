"""``uv_interp: leastsq`` beside a coast: the containing element where no plane fits.

A coast node with one or two elements, or with element centres on one line,
supports no plane.  A particle beside it lies in the water, so the velocity
there is that of the element that contains it; only a point in no element has
none (``ok = False``, the particle ends as ``OUTSIDE``).  Pinned here:

- the cores: the plane fit bit for bit wherever it can be made, the containing
  element elsewhere, on layers, in time (bracket pair, PCHIP) and in the
  depth-linear core;
- every step path: a uniform current carries every particle along a straight
  coast at any distance from it; fused, unfused, compiled, plain Python, ``scan``
  and ``walk`` give the same bits beside the coast;
- the particles that never met such a node keep their path bit for bit,
  RK45 with its rejected trial stages included;
- a channel two cells wide: a particle ends only where the next step crosses
  the coast;
- the diffusivity on elements (``em`` / ``m1``): value and gradient there.

All data are synthetic.  The tests name the mutants of the source that turn
them red.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.numerics.integrators as ig
import kelp.numerics.interpolate as ip
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.mesh import (Mesh, _find_containing_element_local, build_node_to_elems,
                            build_search, find_containing_elements, find_nearest_nodes,
                            set_exact_nearest)
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.numerics.diffusion import (DiffusionStepArgs, kh_gradient_at_point,
                                     kh_value_at_point)
from kelp.numerics.temporal_reconstruct import reconstruct_pchip

ALIVE, OUTSIDE = int(ParticleStatus.ALIVE), int(ParticleStatus.OUTSIDE)
FAILED = int(FailureReason.INTERPOLATION_FAILED)
M = 111120.0
LEVELS = np.array([0.0, 10.0, 20.0, 40.0, 80.0])
STEP = {"euler": ig.euler_step, "rk2": ig.rk2_step, "rk4": ig.rk4_step, "rk45": ig.rk45_step}
STATE = ("lon", "lat", "z", "status", "failure_reason", "u", "v", "nearest_node")


# ---------------------------------------------------------------------------
# meshes and fields
# ---------------------------------------------------------------------------

def _mesh(lon, lat, tri, kind="zlevel"):
    used = np.unique(tri[tri >= 0])
    new = -np.ones(lon.size, dtype=np.int64)
    new[used] = np.arange(used.size)
    tri = np.where(tri >= 0, new[tri], -1).astype(np.int32)
    x, y = lon[used], lat[used]
    last = tri[:, -1]
    rep = (tri.shape[1] == 4) & (last == tri[:, 0])
    cx = np.where(rep, x[tri[:, :3]].mean(1), x[tri].mean(1))
    cy = np.where(rep, y[tri[:, :3]].mean(1), y[tri].mean(1))
    n2e, cnt = build_node_to_elems(x.size, tri)
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0  # noqa: E731
    mesh = Mesh(name="coast", nodes_lon=wrap(x), nodes_lat=y, depth=np.full(x.size, 80.0),
                elem_nodes=tri, elem_center_lon=wrap(cx), elem_center_lat=cy,
                node_to_elems=n2e, node_to_elems_count=cnt,
                sigma=LEVELS / 80.0 if kind == "sigma" else LEVELS.copy(), vertical_coord=kind)
    if kind == "zlevel":
        mesh.metadata["elem_bed"] = np.full(len(tri), 80.0)
        mesh.metadata["uv_data_last_elem"] = np.full(len(tri), LEVELS.size - 2, dtype=np.int64)
    build_search(mesh)
    return mesh


def _grid(nx, ny, h, lon0, lat0, wet=None, kind="zlevel", quads=False):
    """Cells of ``h`` degrees, triangles with alternating diagonals (every second node of a
    straight coast has two elements, corners one or two) or quadrilaterals."""
    X, Y = np.meshgrid(lon0 + h * np.arange(nx + 1), lat0 + h * np.arange(ny + 1))
    tri = []
    for j in range(ny):
        for i in range(nx):
            if wet is not None and not wet(lon0 + h * (i + 0.5), lat0 + h * (j + 0.5)):
                continue
            sw = j * (nx + 1) + i
            se, nw, ne = sw + 1, sw + nx + 1, sw + nx + 2
            if quads:
                tri.append((sw, se, ne, nw))
            elif (i + j) % 2 == 0:
                tri += [(sw, se, ne), (sw, ne, nw)]
            else:
                tri += [(sw, se, nw), (se, ne, nw)]
    return _mesh(X.ravel(), Y.ravel(), np.array(tri), kind)


def _ragged(seed=0, n=13, h=0.05, kind="zlevel", quads=False, lon0=179.7):
    """An irregular mesh over the 180-degree meridian with a fifth of its cells land:
    corners, points and channels of one element."""
    rng = np.random.default_rng(seed)
    g = np.arange(n) * h
    X, Y = np.meshgrid(g, g)
    amp = 0.12 if quads else 0.22
    X = X + rng.uniform(-amp, amp, X.shape) * h
    Y = Y + rng.uniform(-amp, amp, X.shape) * h
    c = np.arange(n * n).reshape(n, n)
    sw, se, nw, ne = (a.ravel() for a in (c[:-1, :-1], c[:-1, 1:], c[1:, :-1], c[1:, 1:]))
    if quads:
        split = rng.random(sw.size) < 0.3
        four = np.stack([sw, se, ne, np.where(split, sw, nw)], 1)
        tri = np.concatenate([four, np.stack([sw, ne, nw, sw], 1)[split]])
    else:
        tri = np.concatenate([np.stack([sw, se, ne], 1), np.stack([sw, ne, nw], 1)])
    tri = tri[rng.random(len(tri)) > 0.2]
    return _mesh(lon0 + X.ravel(), 50.0 + Y.ravel(), tri, kind)


def _seeds(mesh, P, seed=1):
    """Random points of random elements, many of them near an edge or a node."""
    rng = np.random.default_rng(seed)
    e = rng.integers(0, len(mesh.elem_nodes), P)
    w = rng.dirichlet([0.6] * 3, P)
    t = mesh.elem_nodes[e, :3]
    lon = mesh.nodes_lon[t]
    lon = np.where(lon < 0.0, lon + 360.0, lon)
    return (((lon * w).sum(1) + 180.0) % 360.0 - 180.0, (mesh.nodes_lat[t] * w).sum(1),
            rng.uniform(1.0, 60.0, P))


def _field(mesh, seed, three_d=False, scale=0.6, placement="layer", uniform=None, kh=False):
    rng = np.random.default_rng(seed)
    n_el, n = len(mesh.elem_nodes), mesh.nodes_lon.size
    shape = (LEVELS.size - 1, n_el) if three_d else (n_el,)
    if uniform is None:
        u, v = scale * rng.standard_normal(shape), scale * rng.standard_normal(shape)
    else:
        u, v = (np.full(shape, c) for c in uniform)
    kw = {}
    if three_d:
        kw = {"w": np.zeros((LEVELS.size, n)), "uv_vertical": placement}
    if kh:
        kw.update(kh_zonal=rng.uniform(1.0, 30.0, n_el), kh_meridional=rng.uniform(1.0, 30.0, n_el),
                  kh_layout="element")
    return VelocityField(u=u, v=v, eta=np.zeros(n), **kw)


def _start(mesh, lon, lat, z=None, walk=False):
    st = make_state(np.asarray(lon, float), np.asarray(lat, float), z)
    st = st.replace(failure_reason=np.zeros(st.n_particles, dtype=np.int8))
    if walk:
        nn = find_nearest_nodes(mesh, st.lon, st.lat)
        elem, _ = find_containing_elements(mesh, st.lon, st.lat, nn)
        st = st.replace(elem=elem.astype(np.int32))
    return st


def _drive(path, integrator, mesh, fields, st, n_steps, dt, td, w_interp="leastsq", extra=None,
           start=7200.0):
    """``n_steps`` steps from the record at ``start``; ``path``: ``steady`` (one record),
    ``pair`` (two records blended in time) or ``pchip`` (four)."""
    times = 3600.0 * np.arange(len(fields))
    out = []
    for i in range(n_steps):
        t = start + td * i * dt
        k = int(np.floor(t / 3600.0 + 1e-9)) if td > 0 else int(np.ceil(t / 3600.0 - 1e-9)) - 1
        a, b = fields[k], fields[k + 1]
        al = (t - times[k]) / 3600.0
        kw = {} if extra is None else extra(i)
        if path == "steady":
            vel = a
        else:
            vel = a if al < 1e-12 else b if al > 1.0 - 1e-12 else LazyLerpField(a, b, al)
            if integrator != "euler":
                kw.update(vel_next=b if td > 0 else a,
                          dt_to_next=times[k + 1] - t if td > 0 else t - times[k])
            if path == "pchip":
                kw["recon"] = (fields[k - 1:k + 3], list(times[k - 1:k + 3]), t, td)
        st = STEP[integrator](st, vel, mesh, dt, td, w_interp=w_interp, **kw)
        out.append(st)
    return out


def _same(a, b, names=STATE, rows=slice(None)):
    for x, y in zip(a, b):
        for k in names:
            va, vb = getattr(x, k), getattr(y, k)
            assert np.asarray(va)[rows].tobytes() == np.asarray(vb)[rows].tobytes(), k


# ---------------------------------------------------------------------------
# the cores
# ---------------------------------------------------------------------------

def _plane_args(mesh):
    return (mesh.node_to_elems_count, mesh.node_to_elems, mesh.elem_center_lon,
            mesh.elem_center_lat)


def _geo(mesh):
    return mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat


@pytest.mark.parametrize("quads", [False, True])
@pytest.mark.parametrize("td", [1.0, -1.0])
def test_core_is_the_plane_or_the_containing_element(quads, td):
    """At 1500 points: where the plane can be fitted the core equals the fit bit for bit;
    elsewhere it is ``td`` times the containing element's velocity; the points moved off the
    mesh beside such a node give ``ok = False``.

    Mutants: the fallback removed -> red (``ok`` False in the water); the first element of
    the node in place of the containing one -> red; the containing element taken always
    -> red (bits of the fit); ``time_dir`` dropped -> red backward; the fallback without the
    containment test -> red off the mesh."""
    mesh = _ragged(3 if quads else 0, quads=quads)
    f = _field(mesh, 5)
    lon, lat, _ = _seeds(mesh, 1500)
    nn = find_nearest_nodes(mesh, lon, lat)
    n_own = n_other_ring = 0
    for x, y, nd in zip(lon, lat, nn):
        head = (float(x), float(y), int(nd), td, *_plane_args(mesh), f.u, f.v)
        up, vp, okp = ip._leastsq_plane(*head)
        U, V, ok = ip._interp_leastsq_core(*head, *_geo(mesh))
        assert ok
        if okp:
            assert (U, V) == (up, vp)
            continue
        e, inside = _find_containing_element_local(
            float(x), float(y), int(nd), mesh.node_to_elems, mesh.node_to_elems_count, *_geo(mesh))
        assert inside and (U, V) == (td * f.u[e], td * f.v[e])
        n_own += 1
        n_other_ring += e != mesh.node_to_elems[nd, 0]
    assert n_own > 50 and n_other_ring > 10
    # off the mesh: beside the nodes with one element, away from it
    single = np.flatnonzero(mesh.node_to_elems_count == 1)
    n_off = 0
    for nd in single:
        e = mesh.node_to_elems[nd, 0]
        dx = (mesh.nodes_lon[nd] - mesh.elem_center_lon[e] + 180.0) % 360.0 - 180.0
        dy = mesh.nodes_lat[nd] - mesh.elem_center_lat[e]
        x, y = mesh.nodes_lon[nd] + 0.05 * dx, mesh.nodes_lat[nd] + 0.05 * dy
        _, inside = _find_containing_element_local(
            x, y, int(nd), mesh.node_to_elems, mesh.node_to_elems_count, *_geo(mesh))
        if inside:
            continue
        got = ip._interp_leastsq_core(x, y, int(nd), td, *_plane_args(mesh), f.u, f.v, *_geo(mesh))
        assert got == (0.0, 0.0, False)
        n_off += 1
    assert n_off > 3


def test_condition_is_the_singular_fit():
    """Three elements around a node of a straight coast: with their centres on one line
    there is no plane and the containing element is taken, although there are three of them;
    with the middle centre 0.1 % of a cell off the line the plane is fitted as before, its
    weights of several hundred included (a thin fit amplifies the differences between the
    elements: the containing element is not taken to hide that).

    Mutants: the fallback on ``count < 3`` in place of the singular fit -> red (first part);
    the threshold widened to 1e-3 -> red (second part)."""
    lon = np.array([-1.0, 0.0, 1.0, -0.5, 0.5]) * 0.05
    lat = 0.05 * np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    mesh = _mesh(lon, lat, np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4]]))
    f = VelocityField(u=np.array([0.1, 0.2, 0.4]), v=np.array([0.0, 0.1, -0.3]), eta=np.zeros(5))
    h = 0.05
    args = lambda: (0.001, 0.02, 1, 1.0, *_plane_args(mesh), f.u, f.v)  # noqa: E731
    assert mesh.node_to_elems_count[1] == 3
    mesh.elem_center_lat = np.full(3, h / 3.0)
    assert not ip._leastsq_plane(*args())[2]
    assert ip._interp_leastsq_core(*args(), *_geo(mesh)) == (0.2, 0.1, True)
    mesh.elem_center_lat = h / 3.0 + np.array([0.0, 1e-3 * h, 0.0])
    U, V, ok = ip._leastsq_plane(*args())
    assert ok and abs(U) > 2.0
    assert ip._interp_leastsq_core(*args(), *_geo(mesh)) == (U, V, True)


def test_time_cores_equal_the_core_on_the_blended_field():
    """The bracket-pair core at every combination of bracket and stage fraction and the PCHIP
    core equal the steady core on the field blended or reconstructed beforehand, bit for
    bit, at 400 points with and without a plane.  A target record that is not finite is
    not read where its weight is 0.

    Mutants: the containing element read from the bracket's first record only -> red; the
    stage fraction dropped -> red; PCHIP read at the second record -> red."""
    mesh = _ragged(0)
    fields = [_field(mesh, 20 + i) for i in range(4)]
    lon, lat, _ = _seeds(mesh, 400, seed=3)
    nn = find_nearest_nodes(mesh, lon, lat)
    a, b, t = fields[:3]
    blend = lambda x, y, al: y if al > 1.0 - 1e-12 else x if al == 0.0 else (1.0 - al) * x + al * y  # noqa: E731
    times = [0.0, 3600.0, 7200.0, 10800.0]
    rec = reconstruct_pchip(fields, times, 5000.0)
    bad = np.full_like(a.u, np.inf)
    singular = 0
    for x, y, nd in zip(lon.tolist(), lat.tolist(), nn.tolist()):
        singular += not ip._leastsq_plane(x, y, nd, 1.0, *_plane_args(mesh), a.u, a.v)[2]
        for td in (1.0, -1.0):
            for al0 in (0.0, 0.3):
                for al in (0.0, 0.4, 1.0):
                    u = blend(blend(a.u, b.u, al0), t.u, al)
                    v = blend(blend(a.v, b.v, al0), t.v, al)
                    want = ip._interp_leastsq_core(x, y, nd, td, *_plane_args(mesh), u, v,
                                                   *_geo(mesh))
                    ub, vb = (bad, bad) if al0 == 0.0 else (b.u, b.v)
                    ut, vt = (bad, bad) if al == 0.0 else (t.u, t.v)
                    got = ip._interp_leastsq_core_tinterp(
                        x, y, nd, td, al0, al, *_plane_args(mesh), a.u, a.v, ub, vb, ut, vt,
                        *_geo(mesh))
                    assert got == want
            want = ip._interp_leastsq_core(x, y, nd, td, *_plane_args(mesh), rec.u, rec.v,
                                           *_geo(mesh))
            got = ip._interp_leastsq_core_pchip4(
                x, y, nd, td, *times, 5000.0, *_plane_args(mesh),
                *[c for f in fields for c in (f.u, f.v)], *_geo(mesh))
            assert got == want
    assert singular > 15


def test_layer_below_the_bed_of_the_containing_element_is_zero():
    """A corner element whose bed lies above the particle's layer holds zero there: the
    particle stands still and stays in the water; in the layer above it moves."""
    mesh = _grid(3, 2, 0.05, 5.0, 50.0)
    corner = int(np.flatnonzero(mesh.node_to_elems_count == 1)[0])
    e = int(mesh.node_to_elems[corner, 0])
    f = _field(mesh, 0, three_d=True, uniform=(0.1, 0.0))
    f.u[2:, e] = 0.0
    x = 0.8 * mesh.nodes_lon[corner] + 0.2 * mesh.elem_center_lon[e]
    y = 0.8 * mesh.nodes_lat[corner] + 0.2 * mesh.elem_center_lat[e]
    st = _start(mesh, [x, x], [y, y], np.array([15.0, 30.0]))
    out = ig.euler_step(st, f, mesh, 600.0, 1.0)
    assert (out.status == ALIVE).all()
    assert out.u.tolist() == [0.1, 0.0]
    assert abs(out.lon[1] - x) < 1e-12 < out.lon[0] - x


# ---------------------------------------------------------------------------
# a uniform current along a straight coast
# ---------------------------------------------------------------------------

KM = np.array([0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 5.0, 8.0])


def _coast_seeds():
    return (np.full(2 * KM.size, 5.02), np.r_[50.0 + KM * 1e3 / M, 50.25 - KM * 1e3 / M])


def _goes_the_full_way(states, lon0, lat0, n_steps, dt, td):
    end = states[-1]
    assert (end.status == ALIVE).all(), "a particle in the water has ended"
    way = td * 1.0 * n_steps * dt / (M * np.cos(np.deg2rad(lat0)))
    np.testing.assert_allclose(end.lon - lon0, way, rtol=1e-9)
    np.testing.assert_allclose(end.lat, lat0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("integrator,path", [
    ("euler", "steady"), ("euler", "pair"), ("rk2", "steady"), ("rk2", "pair"),
    ("rk2", "pchip"), ("rk4", "steady"), ("rk4", "pair"), ("rk4", "pchip"),
    ("rk45", "steady"), ("rk45", "pair")])
@pytest.mark.parametrize("engine", ["fused", "exact", "unfused", "walk", "python"])
def test_straight_coast_2d(integrator, path, engine, monkeypatch):
    """1 m/s along two straight coasts on a regular mesh of 0.05-degree cells, half of whose
    coast nodes have two elements: after 24 steps of 1800 s (0.6 degrees, 12 cells) every
    particle, 0.1 to 8 km from the coast, has gone the way worked out by hand.

    Mutants: the fallback of one core removed -> red for the kernels that call it, the
    particles within half a cell of the coast end at the first such node; RK45 without the
    containing element at its smallest substep, or at the step start -> red."""
    if integrator == "rk45" and engine not in ("fused", "exact"):
        pytest.skip("rk45 has one kernel")
    if engine in ("unfused", "walk", "python"):
        monkeypatch.setattr(ig, "HAS_NUMBA", False)
    if engine == "python":
        monkeypatch.setattr(ip, "_loop_interp_leastsq", ip._loop_interp_leastsq.py_func)
    mesh = _grid(20, 5, 0.05, 5.0, 50.0)
    set_exact_nearest(mesh, engine == "exact")
    cnt = mesh.node_to_elems_count[mesh.nodes_lat == 50.0]
    assert (cnt == 2).sum() >= 10
    fields = [_field(mesh, 0, uniform=(1.0, 0.0))] * 30
    lon, lat = _coast_seeds()
    st = _start(mesh, lon, lat, walk=engine == "walk")
    n = 6 if engine == "python" else 24
    dt = 1800.0 if n == 24 else 3600.0
    out = _drive(path, integrator, mesh, fields, st, n, dt, 1.0, start=36000.0)
    _goes_the_full_way(out, lon, lat, n, dt, 1.0)


@pytest.mark.parametrize("integrator,path", [
    ("euler", "steady"), ("euler", "pair"), ("rk2", "pair"), ("rk2", "pchip"),
    ("rk4", "pair"), ("rk4", "pchip")])
@pytest.mark.parametrize("vertical", ["layer", "layer_linear", "sigma", "sigma_linear"])
@pytest.mark.parametrize("engine", ["compiled", "walk"])
def test_straight_coast_3d(integrator, path, vertical, engine):
    """The same in 3-D over 8 steps (4 cells) at depths of 1 to 60 m, forward and backward: z-levels and sigma,
    layers and depth-linear velocities (Euler on z-levels: the fused kernels).

    Mutant: the singular fit with every element wet ends the particle in
    ``_interp_leastsq_core_dl`` -> red for the linear placements."""
    mesh = _grid(20, 5, 0.05, 5.0, 50.0, kind="sigma" if "sigma" in vertical else "zlevel")
    fields = [_field(mesh, 0, three_d=True, uniform=(1.0, 0.0),
                     placement="layer_linear" if "linear" in vertical else "layer")] * 30
    lon, lat = _coast_seeds()
    z = np.linspace(1.0, 60.0, lon.size)
    for td, lon0 in ((1.0, lon), (-1.0, lon + 0.9)):
        st = _start(mesh, lon0, lat, z, walk=engine == "walk")
        out = _drive(path, integrator, mesh, fields, st, 8, 1800.0, td, start=36000.0)
        _goes_the_full_way(out, lon0, lat, 8, 1800.0, td)
        np.testing.assert_allclose(out[-1].z, z, rtol=1e-12)


# ---------------------------------------------------------------------------
# the same bits on every engine; the other particles keep theirs
# ---------------------------------------------------------------------------

def _near_singular(mesh, lon, lat):
    nn = find_nearest_nodes(mesh, lon, lat)
    z = np.zeros(len(mesh.elem_nodes))
    return np.array([not ip._leastsq_plane(float(x), float(y), int(k), 1.0, *_plane_args(mesh),
                                           z, z)[2] for x, y, k in zip(lon, lat, nn)])


@pytest.mark.parametrize("integrator,path", [
    ("euler", "steady"), ("euler", "pair"), ("rk2", "steady"), ("rk2", "pair"),
    ("rk2", "pchip"), ("rk4", "steady"), ("rk4", "pair"), ("rk4", "pchip")])
@pytest.mark.parametrize("quads", [False, True])
def test_engines_agree_beside_the_coast(integrator, path, quads, monkeypatch):
    """Random currents on an irregular mesh over the 180-degree meridian: the fused
    kernels, the unfused step and the unfused step with ``elem_search: walk`` give the same
    bits; with Euler no particle that starts in the water ends for want of a velocity.

    Mutant: the containing element from the walk hint, or the fallback missing in one
    fused core -> red."""
    mesh = _ragged(3 if quads else 0, quads=quads)
    fields = [_field(mesh, 40 + i) for i in range(5)]
    lon, lat, _ = _seeds(mesh, 1200)
    assert _near_singular(mesh, lon, lat).sum() > 30
    runs = []
    for engine in ("fused", "unfused", "walk"):
        monkeypatch.setattr(ig, "HAS_NUMBA", engine == "fused")
        st = _start(mesh, lon, lat, walk=engine == "walk")
        runs.append(_drive(path, integrator, mesh, fields, st, 4, 900.0, -1.0))
    _same(runs[0], runs[1])
    _same(runs[0], runs[2])
    if integrator == "euler":
        assert not (runs[0][-1].failure_reason == FAILED).any()


def _without_containing_element(monkeypatch):
    """The step as it was: a particle ends where no plane can be fitted."""
    monkeypatch.setattr(ip, "_loop_interp_leastsq", ip._loop_interp_leastsq.py_func)
    monkeypatch.setattr(ip, "_interp_leastsq_core", lambda *a: ip._leastsq_plane(*a[:-3]))


@pytest.mark.parametrize("integrator", ["euler", "rk2", "rk4"])
def test_other_particles_keep_their_path(integrator, monkeypatch):
    """Against the step that ends a particle at a singular fit: every particle that goes on
    there has the same bits here, step by step, and so has every other one up to the step
    where it ended; some of those go on now."""
    mesh = _ragged(0)
    fields = [_field(mesh, 60 + i) for i in range(5)]
    lon, lat, _ = _seeds(mesh, 700)
    monkeypatch.setattr(ig, "HAS_NUMBA", False)
    new = _drive("pair", integrator, mesh, fields, _start(mesh, lon, lat), 5, 900.0, 1.0)
    _without_containing_element(monkeypatch)
    old = _drive("pair", integrator, mesh, fields, _start(mesh, lon, lat), 5, 900.0, 1.0)
    for a, b in zip(old, new):
        _same([a], [b], rows=a.failure_reason != FAILED)
    ended = old[-1].failure_reason == FAILED
    assert ended.sum() > 30
    assert (new[-1].status[ended] == ALIVE).sum() > 10


def test_rk45_other_particles_keep_their_path(monkeypatch):
    """RK45 rejects a trial substep whose stage has no velocity and tries a smaller one.  A
    particle that got round a singular node that way keeps its path bit for bit: the
    containing element is taken only where the step would have ended the particle.

    Mutant: the containing element allowed from the first trial -> red (particles whose
    first trial substep crosses such a node take other substeps)."""
    mesh = _ragged(1, lon0=10.0)
    vel = _field(mesh, 71)
    lon, lat, _ = _seeds(mesh, 1500, seed=9)
    kernel, eval_ = ig._rk45_kernel_2d.py_func, ig._rk45_eval
    monkeypatch.setattr(ig, "_rk45_kernel_2d", kernel)

    def strict(*a):
        # a[-1]: whether the containing element may be taken
        return (0.0, 0.0, 0.0, 0.0, False) if a[-1] else eval_(*a)

    new = ig.rk45_step(_start(mesh, lon, lat), vel, mesh, 1800.0, 1.0)
    monkeypatch.setattr(ig, "_rk45_eval", strict)
    old = ig.rk45_step(_start(mesh, lon, lat), vel, mesh, 1800.0, 1.0)
    monkeypatch.setattr(ig, "_rk45_eval", lambda *a: eval_(*a[:-1], True))
    free = ig.rk45_step(_start(mesh, lon, lat), vel, mesh, 1800.0, 1.0)
    kept = old.failure_reason != FAILED
    _same([old], [new], rows=kept)
    assert (free.lon[kept] != old.lon[kept]).any(), "no particle got round a singular node: the test shows nothing"
    assert (new.status[~kept] == ALIVE).sum() > 10


# ---------------------------------------------------------------------------
# a channel two cells wide
# ---------------------------------------------------------------------------

def _channel():
    """1.5 x 0.6 degrees with a wall of 0.4 degrees and a gap of two 0.05-degree cells; the
    flow of a stream function constant on both coasts (Laplace between them), 0.5 m/s in
    the gap."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as sl
    gap = lambda x, y: not (0.6 < x < 1.0 and not 50.25 < y < 50.35)  # noqa: E731
    mesh = _grid(30, 12, 0.05, 0.0, 50.0, wet=gap)
    t = mesh.elem_nodes.astype(np.int64)
    lon, lat, n = mesh.nodes_lon, mesh.nodes_lat, mesh.nodes_lon.size
    x = (lon[t] - lon[t[:, :1]]) * np.cos(np.deg2rad(mesh.elem_center_lat))[:, None] * M
    y = (lat[t] - lat[t[:, :1]]) * M
    det = x[:, 1] * y[:, 2] - x[:, 2] * y[:, 1]
    gx = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1) / det[:, None]
    gy = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1) / det[:, None]
    K = (gx[:, :, None] * gx[:, None, :] + gy[:, :, None] * gy[:, None, :]) * det[:, None, None] / 2
    A = sp.csr_matrix((K.ravel(), (np.repeat(t, 3, 1).ravel(), np.tile(t, 3).ravel())), (n, n))
    edges = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1)
    uniq, count = np.unique(edges, axis=0, return_counts=True)
    coast = uniq[count == 1]
    fixed = np.zeros(n, bool)
    fixed[coast] = True
    total = 0.5 * 0.1 * M
    psi = np.where(lat > 50.3, total, 0.0)
    ends = (lon == lon.min()) | (np.abs(lon - lon.max()) < 1e-9)
    psi[ends] = total * (lat[ends] - 50.0) / 0.6
    psi[~fixed] = sl.spsolve(A[~fixed][:, ~fixed].tocsc(), -(A[~fixed][:, fixed] @ psi[fixed]))
    vel = VelocityField(u=(psi[t] * gy).sum(1), v=-(psi[t] * gx).sum(1), eta=np.zeros(n))
    return mesh, vel, coast[~(ends[coast[:, 0]] & ends[coast[:, 1]])]


def _to_coast(mesh, coast, x, y):
    """Distance (m) from ``(x, y)`` to the nearest coast edge."""
    c = np.cos(np.deg2rad(y)) * M
    p = np.stack([(mesh.nodes_lon[coast] - x) * c, (mesh.nodes_lat[coast] - y) * M], -1)
    d = p[:, 1] - p[:, 0]
    s = np.clip(-(p[:, 0] * d).sum(1) / (d * d).sum(1), 0.0, 1.0)
    return float(np.hypot(*(p[:, 0] + s[:, None] * d).T).min())


def test_channel_two_cells_wide():
    """60 particles across the inflow, RK4 at 1800 s for 40 days: the flow has no component
    through the coast, so by hand none should end inside.  With the plane fit alone 28 end
    there, 0.6 to 2.8 km from the coast.  Now 4 do, 8 to 35 m from it, where the next step
    crosses it (pinned: at most 6, within 100 m).

    Mutant: the fallback of ``_interp_leastsq_core`` removed -> red."""
    mesh, vel, coast = _channel()
    lat = np.linspace(50.005, 50.595, 60)
    st = _start(mesh, np.full(60, 0.03), lat)
    dt = 1800.0
    for _ in range(48 * 40):
        st = ig.rk4_step(st, vel, mesh, dt, 1.0)
    inside = (st.status == OUTSIDE) & (st.lon < 1.45)
    assert inside.sum() <= 6, int(inside.sum())
    assert (st.lon > 1.0).sum() >= 50
    for i in np.flatnonzero(inside):
        reach = _to_coast(mesh, coast, st.lon[i], st.lat[i])
        assert reach < 100.0, (i, reach)


# ---------------------------------------------------------------------------
# diffusivity on elements
# ---------------------------------------------------------------------------

def test_kh_on_elements_beside_a_coast():
    """``Kh`` on elements, rising northward from a straight coast.  At a node with two
    elements the value is that of the containing element and the gradient the difference
    over ``dres_m`` of the values so formed: one-sided at the coast, northward, never 0
    (which would gather particles at the coast).  At a point with a plane the offsets keep
    the strict rule: one beside a singular node counts as off the mesh.

    Mutants: the gradient set to 0 at a singular centre -> red; the containing element used
    for the offsets of a regular centre -> red (last part)."""
    mesh = _grid(8, 4, 0.05, 5.0, 50.0)
    kh = 10.0 + 2e-3 * (mesh.elem_center_lat - 50.0) * M
    nd = int(np.flatnonzero((mesh.nodes_lat == 50.0) & (mesh.node_to_elems_count == 2)
                            & (mesh.nodes_lon > 5.1))[0])
    x, y = mesh.nodes_lon[nd] + 0.004, 50.002
    e = _find_containing_element_local(x, y, nd, mesh.node_to_elems, mesh.node_to_elems_count,
                                       *_geo(mesh))[0]
    val, ok = kh_value_at_point(x, y, kh, "element", mesh)
    assert ok and val == kh[e]
    dres = 4000.0
    north = kh_value_at_point(x, y + dres / M, kh, "element", mesh)
    assert north[1] and not kh_value_at_point(x, y - dres / M, kh, "element", mesh)[1]
    gx, gy, ok = kh_gradient_at_point(x, y, dres, kh, "element", mesh)
    assert ok and gy == (north[0] - val) / dres and 5e-4 < gy < 4e-3
    dlon = dres / (np.cos(np.deg2rad(y)) * M)
    k = [kh_value_at_point(x + s * dlon, y, kh, "element", mesh) for s in (1, -1)]
    assert k[0][1] and k[1][1] and gx == (k[0][0] - k[1][0]) / (2.0 * dres)
    # uniform Kh: no drift
    flat = kh_gradient_at_point(x, y, dres, np.full(kh.size, 10.0), "element", mesh)
    assert flat[2] and max(abs(flat[0]), abs(flat[1])) < 1e-15
    # a centre with a plane, its southern offset beside the singular node: one-sided
    yc = 50.03
    yo = yc - dres / 2 / M
    assert find_nearest_nodes(mesh, np.array([x]), np.array([yo]))[0] == nd
    kc = kh_value_at_point(x, yc, kh, "element", mesh)[0]
    kn = kh_value_at_point(x, yc + dres / 2 / M, kh, "element", mesh)[0]
    _, gy, ok = kh_gradient_at_point(x, yc, dres / 2, kh, "element", mesh)
    assert ok and gy == (kn - kc) / (dres / 2)


@pytest.mark.parametrize("scheme", ["em", "m1"])
@pytest.mark.parametrize("integrator", ["euler", "rk4"])
def test_kh_on_elements_ends_no_particle(scheme, integrator, monkeypatch):
    """``em`` and ``m1`` with ``Kh`` on elements, no current, random particles of an
    irregular mesh: one step ends a particle only by a kick over the edge, never for want
    of a diffusivity.  Mutant: the fallback in ``_kh_value_at_xy`` removed -> red."""
    mesh = _ragged(2, lon0=10.0)
    vel = _field(mesh, 5, uniform=(0.0, 0.0), kh=True)
    lon, lat, _ = _seeds(mesh, 1000)
    assert _near_singular(mesh, lon, lat).sum() > 30
    arg = DiffusionStepArgs(scheme, 0.0, 0.0, 7, 0, 0, dres_m=3000.0,
                            composition="combined" if integrator == "euler" else "split_rk")
    monkeypatch.setattr(ig, "_SPLIT_RK_WARNED", set())      # warned once per process and seed
    with pytest.warns(RuntimeWarning) if integrator == "rk4" else _nothing():
        out = STEP[integrator](_start(mesh, lon, lat), vel, mesh, 900.0, 1.0, diffusion=arg)
    assert not (out.failure_reason == FAILED).any()
    assert (out.status == ALIVE).sum() > 850


def _nothing():
    import contextlib
    return contextlib.nullcontext()
