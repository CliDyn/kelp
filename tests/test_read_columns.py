"""3-D steps without a kernel of their own blend only the columns a stage reads (``numerics.read_columns``).

A step that blends the marked columns gives the same bits as one that blends the whole field.  Outside the
marked columns the buffer holds NaN, so a scheme that reads a column nobody marked shows here as a difference.
"""
import dataclasses

import numpy as np
import pytest

from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.mesh import Mesh, build_node_to_elems, build_search, find_nearest_nodes
from kelp.core.particles import make_state
from kelp.numerics import integrators as I
from kelp.numerics import read_columns as RC
from kelp.numerics.interpolate import get_interpolator

Z = np.array([0.0, 5.0, 15.0, 40.0, 90.0, 200.0, 500.0])
STEPS = {"euler": I._euler_step_unfused, "rk2": I._rk2_step_unfused, "rk4": I._rk4_step_unfused}


def _mesh(vertical="zlevel", width=3):
    """A Delaunay mesh of random points across the date line, with an island: the element that holds a point
    often lies in the second ring around its nearest node."""
    from scipy.spatial import Delaunay
    rng = np.random.default_rng(3)
    x, y = rng.uniform(178.0, 182.0, 700), rng.uniform(60.0, 62.0, 700)
    tri = Delaunay(np.column_stack((x * 0.5, y))).simplices.astype(np.int32)
    cx, cy = x[tri].mean(1), y[tri].mean(1)
    keep = np.hypot((cx - 180.4) * 0.5, cy - 61.0) > 0.25                 # the island
    tri, cx, cy = tri[keep], cx[keep], cy[keep]
    if width == 4:                                                       # a pad, and a repeated first vertex
        pad = np.where(np.arange(len(tri)) % 2, -1, tri[:, 0]).astype(np.int32)
        tri = np.ascontiguousarray(np.column_stack((tri, pad)))
    wrap = lambda a: (a + 180.0) % 360.0 - 180.0
    table, count = build_node_to_elems(x.size, tri)
    deep = 60.0 + 440.0 * rng.random(x.size)
    m = Mesh(name="random", nodes_lon=wrap(x), nodes_lat=y, depth=deep, elem_nodes=tri, elem_center_lon=wrap(cx),
             elem_center_lat=cy, node_to_elems=table, node_to_elems_count=count,
             sigma=Z.copy() if vertical == "zlevel" else 1.0 - Z / Z[-1], vertical_coord=vertical)
    if vertical == "zlevel":                                             # the bottoms of the elements
        bed = np.minimum(np.searchsorted(Z, deep[tri[:, :3]].mean(1)), Z.size - 1)
        m.metadata.update(uv_data_last_elem=(bed - 1).astype(np.int64), elem_bed=Z[bed])
        m.depth = np.zeros(x.size)
        np.maximum.at(m.depth, tri[:, :3].ravel(), np.repeat(Z[bed], 3))
    build_search(m)
    return m


def _records(mesh, layout, placement, dtype=np.float64):
    rng = np.random.default_rng(8)
    n = mesh.n_nodes if layout == "node" else mesh.n_elements
    rows = Z.size if placement == "level" else Z.size - 1
    return [VelocityField(u=(0.6 * rng.standard_normal((rows, n))).astype(dtype),
                          v=(0.6 * rng.standard_normal((rows, n))).astype(dtype),
                          w=(3e-4 * rng.standard_normal((Z.size, mesh.n_nodes))).astype(dtype),
                          eta=0.3 * rng.standard_normal(mesh.n_nodes), uv_layout=layout, uv_vertical=placement)
            for _ in range(2)]


def _state(mesh, n=400, walk=False):
    rng = np.random.default_rng(4)
    lon, lat = rng.uniform(178.0, 182.0, n), rng.uniform(60.0, 62.0, n)
    lon = (lon + 180.0) % 360.0 - 180.0
    nn = find_nearest_nodes(mesh, lon, lat)
    st = make_state(lon, lat, rng.random(n) * mesh.depth[nn])
    st = st.replace(failure_reason=np.zeros(n, dtype=np.int8), nearest_node=nn)
    st.status[::7] = 3                                                   # dead particles read nothing
    if walk:
        from kelp.core.mesh import find_containing_elements
        elem, ok = find_containing_elements(mesh, lon, lat, nn)
        st = st.replace(elem=np.where(ok, elem, -1).astype(np.int32))
    return st


def _step(monkeypatch, limit, step, mesh, recs, st, **kw):
    """One step from a blend of the two records, the later stages between it and the second."""
    monkeypatch.setattr(RC, "WHOLE_ABOVE", limit)
    start = LazyLerpField(*recs, 0.3)
    out = STEPS[step](st, start, mesh, 1800.0, 1.0, 0, True, vel_next=recs[1], dt_to_next=5000.0, **kw)
    return out, start


def _same(a, b):
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.tobytes() == y.tobytes(), f.name


def _check(monkeypatch, step, mesh, recs, st, **kw):
    whole, seen = _step(monkeypatch, 0.0, step, mesh, recs, st, **kw)
    assert "u" in vars(seen)
    few, start = _step(monkeypatch, np.inf, step, mesh, recs, st, **kw)
    assert not {"u", "v", "w"} & set(vars(start))                        # no field was blended whole
    _same(whole, few)
    alive = whole.status == 1
    assert alive.sum() > 100 and np.isfinite(few.lon[alive]).all()
    assert all(np.isnan(b).all() for b in RC.buffers())                  # nothing old is left behind


UV = [("element", "leastsq", "layer"), ("element", "leastsq", "layer_linear"),
      ("element", "barycentric", "layer"), ("element", "barycentric", "layer_linear"),
      ("element", "edge_leastsq", "layer"), ("element", "edge_leastsq", "layer_linear"),
      ("node", "barycentric", "layer"), ("node", "barycentric", "layer_linear"), ("node", "barycentric", "level")]


@pytest.mark.parametrize("layout, uv, placement, vertical", [
    (*c, v) for c in UV for v in ("zlevel", "sigma") if (c[2], v) != ("level", "sigma")])
def test_every_scheme_of_u_and_v_reads_marked_columns_only(monkeypatch, layout, uv, placement, vertical):
    mesh = _mesh(vertical)
    _check(monkeypatch, "rk2", mesh, _records(mesh, layout, placement), _state(mesh), uv_interp=uv)


@pytest.mark.parametrize("vertical", ["zlevel", "sigma"])
@pytest.mark.parametrize("w", ["nearest", "leastsq", "barycentric", "idw"])
def test_every_scheme_of_w_reads_marked_columns_only(monkeypatch, w, vertical):
    mesh = _mesh(vertical)
    _check(monkeypatch, "rk2", mesh, _records(mesh, "element", "layer"), _state(mesh), w_interp=w)


@pytest.mark.parametrize("vertical", ["zlevel", "sigma"])
def test_w_of_a_particle_alone(monkeypatch, vertical):
    """Among many particles the columns a scheme reads may be filled for a neighbour; one particle at a time shows
    whether its own are.  On sigma layers w beside the long side of an obtuse triangle comes from a triangle that the
    nearest node is no corner of.

    Mutant: the nodes around the nearest node listed for every scheme (z is NaN)."""
    from kelp.core.mesh import find_containing_elements
    from kelp.numerics.integrators import _compute_w
    mesh, st = _mesh(vertical), _state(_mesh(vertical))
    elem, ok = find_containing_elements(mesh, st.lon, st.lat, st.nearest_node)
    far = ok & ~(mesh.elem_nodes[elem] == st.nearest_node[:, None]).any(1) & (st.status == 1)
    recs = _records(mesh, "element", "layer")
    monkeypatch.setattr(RC, "WHOLE_ABOVE", np.inf)
    for scheme in ("nearest", "leastsq", "barycentric", "idw"):
        for i in [*np.flatnonzero(far)[:12], *np.flatnonzero(ok & ~far & (st.status == 1))[:4]]:
            one = np.arange(st.lon.size) == i
            few, whole = LazyLerpField(*recs, 0.3), LazyLerpField(*recs, 0.3)
            whole.w                                                      # blended before it is read
            got, want = (_compute_w(v, mesh, st.z, st.nearest_node, one, 1.0, scheme, st.lon, st.lat)
                         for v in (few, whole))
            assert "w" not in vars(few) and np.isfinite(want[i]) and got.tobytes() == want.tobytes(), (scheme, i)


@pytest.mark.parametrize("layout, uv, placement", [c for c in UV if c[2] != "layer_linear"])
def test_u_and_v_of_a_particle_alone(monkeypatch, layout, uv, placement):
    from kelp.core.mesh import find_containing_elements
    mesh, st = _mesh(), _state(_mesh())
    elem, ok = find_containing_elements(mesh, st.lon, st.lat, st.nearest_node)
    far = ok & ~(mesh.elem_nodes[elem] == st.nearest_node[:, None]).any(1) & (st.status == 1)
    recs, layer, read = _records(mesh, layout, placement), np.zeros(st.lon.size, dtype=np.int64), get_interpolator(uv)
    monkeypatch.setattr(RC, "WHOLE_ABOVE", np.inf)
    for i in [*np.flatnonzero(far)[:12], *np.flatnonzero(ok & ~far & (st.status == 1))[:4]]:
        one = st.replace(status=np.where(np.arange(st.lon.size) == i, 1, 3).astype(st.status.dtype))
        few, whole = LazyLerpField(*recs, 0.3), LazyLerpField(*recs, 0.3)
        whole.u, whole.v
        got = RC.reading_columns(read, uv)(one, mesh, few, st.nearest_node, 1.0, layer)
        want = read(one, mesh, whole, st.nearest_node, 1.0, layer)
        assert "u" not in vars(few) and want[2][i] and [x.tobytes() for x in got] == [x.tobytes() for x in want], i


@pytest.mark.parametrize("step", ["rk2", "rk4"])
def test_a_whole_step_of_a_particle_alone_on_sigma_layers(monkeypatch, step):
    """At the surface, in the middle and at the bed; also where only a later stage lies in a triangle that its nearest
    node is no corner of.

    Mutant: as above, z is NaN."""
    from kelp.core.mesh import find_containing_elements
    mesh, st = _mesh("sigma"), _state(_mesh("sigma"))
    recs, stages = _records(mesh, "element", "layer"), []
    read = RC.w_columns

    def seen(mesh, vel, scheme, lons, lats, nn, mask):
        elem, ok = find_containing_elements(mesh, lons, lats, nn)
        stages.append(ok & mask & ~(mesh.elem_nodes[elem] == np.asarray(nn)[:, None]).any(1))
        return read(mesh, vel, scheme, lons, lats, nn, mask)

    monkeypatch.setattr(I, "w_columns", seen)
    kw = dict(w_interp="barycentric")
    whole, _ = _step(monkeypatch, 0.0, step, mesh, recs, st, **kw)
    monkeypatch.setattr(I, "w_columns", read)
    alive = whole.status == 1
    later = np.flatnonzero(alive & ~stages[0] & np.any(stages[1:], axis=0))
    assert later.size >= 2
    for i in [*later[:6], *np.flatnonzero(alive & ~np.any(stages, axis=0))[:2]]:
        for share in (0.0, 0.5, 1.0):
            one = st.replace(status=np.where(np.arange(st.lon.size) == i, 1, 3).astype(st.status.dtype),
                             z=share * mesh.depth[st.nearest_node])
            want, _ = _step(monkeypatch, 0.0, step, mesh, recs, one, **kw)
            got, start = _step(monkeypatch, np.inf, step, mesh, recs, one, **kw)
            assert not {"u", "v", "w"} & set(vars(start)) and np.isfinite(want.z[i]) and want.status[i] == 1
            _same(want, got)


@pytest.mark.parametrize("step", ["euler", "rk4"])
def test_the_other_steps(monkeypatch, step):
    mesh = _mesh()
    _check(monkeypatch, step, mesh, _records(mesh, "element", "layer"), _state(mesh), w_interp="barycentric")


@pytest.mark.parametrize("placement", ["layer", "layer_linear"])
@pytest.mark.parametrize("w", ["nearest", "leastsq"])
def test_the_compiled_euler_step_gives_way(monkeypatch, w, placement):
    """The compiled 3-D Euler step takes whole fields: with few particles the other form of the step runs."""
    mesh = _mesh()
    recs, st, out = _records(mesh, "element", placement), _state(mesh), []
    for limit in (0.0, np.inf):
        monkeypatch.setattr(RC, "WHOLE_ABOVE", limit)
        start = LazyLerpField(*recs, 0.3)
        out.append(I.euler_step(st, start, mesh, 1800.0, time_dir=-1.0, w_interp=w))
        assert ("u" in vars(start)) == (limit == 0.0)
    _same(*out)


@pytest.mark.parametrize("uv", ["barycentric", "edge_leastsq"])
def test_the_element_of_the_walk(monkeypatch, uv):
    mesh = _mesh(width=4)
    _check(monkeypatch, "rk4", mesh, _records(mesh, "element", "layer"), _state(mesh, walk=True), uv_interp=uv)


def test_records_in_single_precision(monkeypatch):
    mesh = _mesh()
    recs = _records(mesh, "element", "layer", np.float32)
    for r in recs:                                                       # as records of a shared folder are
        r.u.flags.writeable = False
    _check(monkeypatch, "rk2", mesh, recs, _state(mesh))


def test_the_mesh_has_particles_whose_element_is_in_the_second_ring():
    from kelp.core.mesh import find_containing_elements
    mesh, st = _mesh(), _state(_mesh())
    elem, ok = find_containing_elements(mesh, st.lon, st.lat, st.nearest_node)
    far = ok & ~(mesh.elem_nodes[elem] == st.nearest_node[:, None]).any(1)
    assert far.sum() > 10


@pytest.mark.parametrize("placement", ["layer", "layer_linear"])
def test_the_fallback_of_leastsq_reads_an_element_of_the_second_ring(monkeypatch, placement):
    """The nearest node touches one element, too few for a plane; the point lies in another element."""
    lon, lat = 0.01 * np.array([[0, -0.5], [-2, 0], [2, -0.25], [2, 0], [0, 3], [3, 3]]).T
    tri = np.array([[0, 2, 1], [1, 2, 3], [1, 3, 4], [3, 5, 4]], dtype=np.int32)
    table, count = build_node_to_elems(6, tri)
    mesh = Mesh(name="four", nodes_lon=lon, nodes_lat=lat, depth=np.full(6, 500.0), elem_nodes=tri,
                elem_center_lon=lon[tri].mean(1), elem_center_lat=lat[tri].mean(1), node_to_elems=table,
                node_to_elems_count=count, sigma=Z.copy(), vertical_coord="zlevel",
                metadata=dict(uv_data_last_elem=np.full(4, 5), elem_bed=np.full(4, 500.0)))
    build_search(mesh)
    st = make_state(np.array([0.0]), np.array([0.002]), np.array([20.0]))
    recs = _records(mesh, "element", placement)
    monkeypatch.setattr(RC, "WHOLE_ABOVE", np.inf)
    start, layer = LazyLerpField(*recs, 0.3), np.array([2])
    got = RC.reading_columns(get_interpolator("leastsq"), "leastsq")(st, mesh, start, np.array([0]), 1.0, layer)
    want = get_interpolator("leastsq")(st, mesh, LazyLerpField(*recs, 0.3), np.array([0]), 1.0, layer)
    assert want[2][0] and "u" not in vars(start)
    assert [x.tobytes() for x in got] == [x.tobytes() for x in want]


def test_a_step_that_raises_leaves_no_old_values(monkeypatch):
    mesh, st = _mesh(), _state(_mesh())
    recs = _records(mesh, "element", "layer")

    def broken(*a, **k):
        raise RuntimeError("stop")
    monkeypatch.setattr(RC, "WHOLE_ABOVE", np.inf)
    with pytest.raises(RuntimeError, match="stop"):
        RC.reading_columns(broken, "leastsq")(st, mesh, LazyLerpField(*recs, 0.3), st.nearest_node, 1.0,
                                              np.zeros(st.n_particles, dtype=np.int64))
    assert RC.buffers() and all(np.isnan(b).all() for b in RC.buffers())


def test_a_call_inside_a_call_has_an_array_of_its_own(monkeypatch):
    mesh, st = _mesh(), _state(_mesh())
    monkeypatch.setattr(RC, "WHOLE_ABOVE", np.inf)
    (a, b), at = _records(mesh, "element", "layer"), (st.lon, st.lat, st.nearest_node, st.alive_mask)
    node = st.nearest_node[1]
    with RC.w_columns(mesh, LazyLerpField(a, b, 0.3), "nearest", *at) as outer:
        before = outer[:, node].copy()
        with RC.w_columns(mesh, LazyLerpField(a, b, 0.8), "nearest", *at) as inner:
            assert np.array_equal(inner[:, node], 0.19999999999999996 * a.w[:, node] + 0.8 * b.w[:, node])
        assert np.array_equal(outer[:, node], before)


def test_a_run_gives_its_arrays_back(monkeypatch):
    from kelp import tracking
    RC._put_back("w", np.full((2, 3), np.nan))
    monkeypatch.setattr(tracking, "_run_single_realization", lambda *a, **k: "record")
    assert tracking.run_single_realization() == "record" and RC.buffers() == []


def test_without_compiled_code_the_whole_field_is_blended(monkeypatch):
    monkeypatch.setattr(RC, "_compiled", lambda: False)
    assert RC._dearer(RC._NEAREST, 1, 1, 10**9)


def test_many_particles_blend_the_whole_field(monkeypatch):
    mesh = _mesh()
    recs, st = _records(mesh, "element", "layer_linear"), _state(mesh, 5000)
    start = LazyLerpField(*recs, 0.3)
    I._rk2_step_unfused(st, start, mesh, 1800.0, 1.0, 0, True, vel_next=recs[1], dt_to_next=5000.0)
    assert "u" in vars(start)


def test_a_field_that_is_blended_already_is_read_as_it_is(monkeypatch):
    mesh, st = _mesh(), _state(_mesh())
    recs = _records(mesh, "element", "layer")
    monkeypatch.setattr(RC, "WHOLE_ABOVE", np.inf)
    vel = LazyLerpField(*recs, 0.3)
    u, v, seen = vel.u, vel.v, []

    def look(state, mesh, vel, *a):
        seen.append((vel.u is u, vel.v is v))
    RC.reading_columns(look, "leastsq")(st, mesh, vel, st.nearest_node, 1.0, np.zeros(st.n_particles, dtype=np.int64))
    assert seen == [(True, True)]
