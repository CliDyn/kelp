"""Averages of velocity and scalars over the depth range of a draft.

The hand values belong to one column: interfaces at 0, 10, 25, 50, 100, 200 and 400 m,
``u`` = 0.30, 0.25, 0.20, 0.10, 0.05, 0.00 m/s and ``T`` = 5, 4, 3, 2, 1, 0 in its layers.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.core.mesh import build_search, find_nearest_nodes
from kelp.numerics.column_mean import (
    column_scalar_mean,
    column_table,
    column_top_uv,
    column_uv,
)
from kelp.numerics.interpolate import (
    _interp_barycentric_core_tinterp_3d,
    _interp_leastsq_core,
    _interp_leastsq_core_tinterp,
)
from kelp.numerics.sampling import _bed_columns
from kelp.readers import _apply_max_levels
from tests._bitwise import assert_bitwise
from tests.test_3d_analytical import _make_mesh

Z = np.array([0.0, 10.0, 25.0, 50.0, 100.0, 200.0, 400.0])
U = np.array([0.30, 0.25, 0.20, 0.10, 0.05, 0.00])
T = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.0])
LAYOUTS = ("node", "element")


def _mesh(bed=400.0, last=None, n=5):
    """A patch of ``n x n`` nodes around (5, 5); ``last`` declares the last wet layer."""
    mesh = _make_mesh(5.0, 5.0, span=1.0, nx=n, ny=n, z_levels=Z, bottom_depth=bed)
    mesh.metadata = {}
    if last is not None:
        mesh.metadata.update(
            node_last_layer=np.full(mesh.n_nodes, last, np.int32),
            elem_last_layer=np.full(mesh.n_elements, last, np.int32),
            elem_bed=np.full(mesh.n_elements, bed))
    return mesh


def _size(mesh, layout):
    return mesh.n_nodes if layout == "node" else mesh.n_elements


def _points(n, seed=0, half=0.95):
    lon, lat = np.random.default_rng(seed).uniform(5.0 - half, 5.0 + half, (2, n))
    return lon, lat


def _six(u, v=None):
    """One record as all three."""
    return (u, u if v is None else v) * 3


def _uv(mesh, layout, u, depth, *, n_layers=6, lon=None, lat=None, **time):
    """``column_uv`` with the layer values ``u`` (or a field) at some points of one depth."""
    if lon is None:
        lon, lat = _points(4)
    u = np.asarray(u)
    if u.ndim == 1:
        u = np.repeat(u[:, None], _size(mesh, layout), axis=1)
    out = column_uv(mesh, column_table(mesh, layout, n_layers), layout, _six(u, 2.0 * u),
                    time.get("alpha0", 0.0), time.get("alpha", 0.0), lon, lat,
                    np.broadcast_to(np.float64(depth), lon.shape).copy(),
                    np.ones(lon.shape, bool))
    np.testing.assert_array_equal(out[4], 1.0)
    np.testing.assert_allclose(out[3], 2.0 * out[2], rtol=1e-12, atol=1e-15)
    return out


def _scalar(mesh, x, depth, *, method="barycentric", x_b=None, alpha=0.0, n_layers=6, **kw):
    lon, lat = _points(4)
    spread = lambda a: np.repeat(np.asarray(a, float)[:, None], mesh.n_nodes, axis=1)
    x = spread(x)
    return column_scalar_mean(mesh, column_table(mesh, "node", n_layers), x,
                              x if x_b is None else spread(x_b), alpha, lon, lat,
                              np.full(4, float(depth)), np.ones(4, bool), method=method, **kw)


def _hand_mean(u, depth, last, bed):
    """The mean over ``[0, depth]`` of one column, written out layer by layer."""
    total = 0.0
    for k in range(last + 1):
        lower = bed if k == last else Z[k + 1]
        total += max(min(lower, bed, depth) - Z[k], 0.0) * u[k]
    return total / depth


@pytest.mark.parametrize("layout", LAYOUTS)
def test_partial_layer(layout):
    """Mutant: divided by the lower interface of the layer that holds the keel -> red."""
    u_top, _, u_anom, _, _ = _uv(_mesh(), layout, U, 70.0)
    np.testing.assert_allclose(u_top + u_anom, 0.196428571428571429, rtol=0, atol=1e-14)
    np.testing.assert_allclose(u_top, 0.30, rtol=0, atol=1e-14)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_velocity_zero_below_bed(layout):
    """The bed at 60 m, inside the layer from 50 to 100 m, which is wet.

    Mutant: the last wet layer taken to its lower interface -> red (0.196428571429)."""
    u_top, _, u_anom, _, _ = _uv(_mesh(60.0, last=3), layout, U, 70.0)
    np.testing.assert_allclose(u_top + u_anom, 0.182142857142857143, rtol=0, atol=1e-14)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_partial_cell_deeper_than_interface(layout):
    """The last wet layer (25 to 50 m) reaches a bed at 56 m; the layer below is never read.

    Mutant: the last wet layer cut at its lower interface -> red (0.167857142857)."""
    u = np.where(np.arange(6) == 3, 9.0, U)
    u_top, _, u_anom, _, _ = _uv(_mesh(56.0, last=2), layout, u, 70.0)
    np.testing.assert_allclose(u_top + u_anom, 0.185, rtol=0, atol=1e-14)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layer_at_a_depth(layout):
    """The velocity of the layer that holds the depth: 0.10 m/s at 70 m (50 to 100 m); a depth on
    an interface belongs to the layer above it; a depth of 0 gives the top layer.  With the bed at
    60 m the deepest wet layer (the one from 50 m) stands for every depth below, and with the
    last wet layer from 25 m the 9 m/s stored under it are never read.

    Mutants: the interface in the layer below -> red (50 m); a depth below the bed at rest -> red;
    the mean in place of the layer -> red."""
    def at(depth, mesh=_mesh(), u=U):
        u = np.repeat(np.asarray(u)[:, None], _size(mesh, layout), axis=1)
        lon, lat = _points(4)
        a, b, da, db, ok = column_uv(mesh, column_table(mesh, layout, 6), layout, _six(u, -u),
                                     0.0, 0.0, lon, lat, np.full(4, float(depth)),
                                     np.ones(4, bool), at_depth=True)
        assert ok.all()
        np.testing.assert_allclose(b + db, -(a + da), rtol=0, atol=1e-15)
        assert np.ptp(a + da) < 1e-14
        return a[0] + da[0]
    for depth, want in ((70.0, 0.10), (50.0, 0.20), (50.001, 0.10), (100.0, 0.10), (5.0, 0.30),
                        (0.0, 0.30), (399.0, 0.0), (900.0, 0.0)):
        assert at(depth) == pytest.approx(want, abs=1e-14), depth
    assert at(300.0, _mesh(60.0, last=3)) == pytest.approx(0.10, abs=1e-14)
    dry = np.where(np.arange(6) >= 3, 9.0, U)
    assert at(300.0, _mesh(56.0, last=2), dry) == pytest.approx(0.20, abs=1e-14)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layer_at_a_depth_is_interpolated_as_the_top(layout):
    """In random fields the velocity at 70 m is what the top layer would give if the fields of the
    layer from 50 to 100 m stood there, with the same weights in space and between the records.

    Mutant: the record the step moves to left out -> red."""
    mesh, rng = _mesh(), np.random.default_rng(8)
    fields = tuple(rng.uniform(-1, 1, (6, _size(mesh, layout))) for _ in range(6))
    lon, lat = _points(200, seed=3)
    where = (0.3, 0.6, lon, lat)
    sel = np.ones(200, bool)
    a, b, da, db, ok = column_uv(mesh, column_table(mesh, layout, 6), layout, fields, *where,
                                 np.full(200, 70.0), sel, at_depth=True)
    u, v, want_ok = column_top_uv(mesh, layout, [f[3] for f in fields], *where, sel)
    np.testing.assert_allclose(a + da, u, rtol=0, atol=1e-12)
    np.testing.assert_allclose(b + db, v, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(ok, want_ok)


@pytest.mark.parametrize("method", ["barycentric", "nearest"])
def test_scalar_holds_below_bed(method):
    """Mutant: zero below the bed -> red."""
    value, ok = _scalar(_mesh(60.0, last=3), T, 70.0, method=method)
    np.testing.assert_allclose(value, 3.214285714285714286, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(ok, 1.0)
    stored = np.where(np.arange(6) > 2, 9.0, T)              # 9 below the last wet layer
    value, _ = _scalar(_mesh(60.0, last=2), stored, 150.0, method=method)
    np.testing.assert_allclose(value, (50.0 + 60.0 + 75.0 + 100 * 3.0) / 150.0, rtol=1e-13)


def test_scalar_without_a_depth():
    """A depth of zero or less gives the top layer."""
    for depth in (0.0, -3.0):
        np.testing.assert_allclose(_scalar(_mesh(), T, depth)[0], 5.0, rtol=1e-14)


def test_members_with_different_beds():
    """Every member of the stencil ends at its own bed.  Nodes: the centre of a triangle with
    beds at 400, 60 and 60 m.  Elements: the plane through the hand means of all elements.

    Mutant: one bed for the whole stencil -> red."""
    mesh = _mesh(400.0, last=5)
    e = 13
    lon, lat = mesh.elem_center_lon[[e]], mesh.elem_center_lat[[e]]
    shallow = mesh.elem_nodes[e, 1:]
    mesh.depth[shallow] = 60.0
    mesh.metadata["node_last_layer"][shallow] = 3
    u_top, _, u_anom, _, _ = _uv(mesh, "node", U, 70.0, lon=lon, lat=lat)
    want = (0.196428571428571429 + 2 * 0.182142857142857143) / 3
    np.testing.assert_allclose(u_top + u_anom, want, rtol=0, atol=1e-13)

    rng = np.random.default_rng(3)
    last = rng.integers(0, 6, mesh.n_elements)
    bed = Z[last] + rng.uniform(0.6, 1.2, last.size) * np.diff(Z)[last]
    mesh.metadata.update(elem_last_layer=last, elem_bed=bed)
    u = rng.uniform(-1, 1, (6, mesh.n_elements))
    means = np.array([_hand_mean(u[:, j], 130.0, last[j], bed[j]) for j in range(last.size)])
    lon, lat = _points(60, seed=4)
    u_top, _, u_anom, _, _ = _uv(mesh, "element", u, 130.0, lon=lon, lat=lat)
    nearest = find_nearest_nodes(mesh, lon, lat)
    want = [_interp_leastsq_core(
        x, y, n, 1.0, mesh.node_to_elems_count, mesh.node_to_elems, mesh.elem_center_lon,
        mesh.elem_center_lat, means, means, mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat)[0]
        for x, y, n in zip(lon, lat, nearest)]
    np.testing.assert_allclose(u_top + u_anom, want, rtol=0, atol=1e-12)


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("u", [0.3, 0.1, -0.7, -0.0])
@pytest.mark.parametrize("reverse", [False, True])
def test_uniform_column_is_exact_zero(layout, u, reverse):
    """Not a bit is left of a uniform column, also not a minus sign; the elements around a node
    and the vertices of an element in either order.

    Mutant: the weighted mean minus the top value -> red (rounding is left)."""
    mesh = _mesh(820.0)
    if reverse:
        mesh.elem_nodes = mesh.elem_nodes[:, ::-1].copy()
        for node, count in zip(mesh.node_to_elems, mesh.node_to_elems_count):
            node[:count] = node[:count][::-1].copy()
    lon, lat = _points(300, seed=1)
    out = _uv(mesh, layout, np.full(6, u), np.linspace(0.0, 820.0, 300), lon=lon, lat=lat)
    assert_bitwise(out[2], np.zeros(300))
    assert_bitwise(out[3], np.zeros(300))


@pytest.mark.parametrize("alpha0, alpha", [(0.0, 0.0), (0.3, 0.0), (0.0, 0.6), (0.3, 0.6),
                                           (0.3, 1.0)])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_top_matches_the_step(layout, alpha0, alpha):
    """The top layer is, bit for bit, the velocity the step kernels interpolate, on a mesh with
    moved nodes, also at the corners where a plane cannot be fitted.

    Mutant: other weights -> red."""
    mesh = _mesh(n=12)
    rng = np.random.default_rng(5)
    inner = (np.abs(mesh.nodes_lon - 5.0) < 0.99) & (np.abs(mesh.nodes_lat - 5.0) < 0.99)
    mesh.nodes_lon[inner] += rng.uniform(-0.04, 0.04, inner.sum())
    mesh.nodes_lat[inner] += rng.uniform(-0.04, 0.04, inner.sum())
    mesh.elem_center_lon = mesh.nodes_lon[mesh.elem_nodes].mean(axis=1)
    mesh.elem_center_lat = mesh.nodes_lat[mesh.elem_nodes].mean(axis=1)
    build_search(mesh)
    fields = tuple(rng.uniform(-1, 1, (6, _size(mesh, layout))) for _ in range(6))
    lon, lat = _points(500, seed=2, half=0.999)
    nearest = find_nearest_nodes(mesh, lon, lat)
    search = (mesh.elem_nodes, mesh.nodes_lon, mesh.nodes_lat)
    if layout == "node":
        want = [_interp_barycentric_core_tinterp_3d(
            x, y, n, 1.0, 0, alpha0, alpha, mesh.node_to_elems, mesh.node_to_elems_count,
            *search, *fields, mesh.r_earth) for x, y, n in zip(lon, lat, nearest)]
    else:
        surface = [f[0] for f in fields]
        want = [_interp_leastsq_core_tinterp(
            x, y, n, 1.0, alpha0, alpha, mesh.node_to_elems_count, mesh.node_to_elems,
            mesh.elem_center_lon, mesh.elem_center_lat, *surface, *search)
            for x, y, n in zip(lon, lat, nearest)]
    want = np.array(want, dtype=np.float64).T
    sel = np.ones(500, bool)
    full = column_uv(mesh, column_table(mesh, layout, 6), layout, fields, alpha0, alpha,
                     lon, lat, rng.uniform(1, 300, 500), sel)
    layered = column_top_uv(mesh, layout, fields, alpha0, alpha, lon, lat, sel)
    flat = column_top_uv(mesh, layout, [f[0] for f in fields], alpha0, alpha, lon, lat, sel)
    for got in (full[:2] + full[4:], layered, flat):
        for name, a, b in zip(("u", "v", "ok"), got, want):
            assert_bitwise(a, b, name)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_time_weights(layout):
    """Records times 1 and 3, the record moved to times 5; a record that is not used may be
    missing.  Mutant: ``alpha`` left out -> red."""
    mesh = _mesh()
    lon, lat = _points(4)
    base = np.repeat(U[:, None], _size(mesh, layout), axis=1)
    nan = np.full_like(base, np.nan)
    table = column_table(mesh, layout, 6)
    for (a, b, t), alpha0, alpha, factor in [((1, 3, 5), 0.25, 0.5, 3.25),
                                             ((None, None, 5), 0.25, 1.0, 5.0),
                                             ((1, 3, None), 0.25, 0.0, 1.5),
                                             ((1, None, None), 0.0, 0.0, 1.0)]:
        arrays = [nan if f is None else f * base for f in (a, a, b, b, t, t)]
        u_top, v_top, u_anom, v_anom, _ = column_uv(
            mesh, table, layout, arrays, alpha0, alpha, lon, lat, np.full(4, 70.0),
            np.ones(4, bool))
        for got in (u_top + u_anom, v_top + v_anom):
            np.testing.assert_allclose(got, factor * 0.196428571428571429, rtol=1e-13)
    mean = 225.0 / 70.0                                      # 50 + 60 + 75 + 40 over 70 m
    for alpha, factor in [(0.0, 1.0), (0.25, 1.5), (1.0, 3.0)]:
        value, _ = _scalar(mesh, T if alpha < 1 else T * np.nan, 70.0,
                           x_b=3.0 * T if alpha > 0 else T * np.nan, alpha=alpha)
        np.testing.assert_allclose(value, factor * mean, rtol=1e-13)


def test_clamped_quadratic():
    """``max(c1 x + c2 x^2, 0)`` layer by layer, then the mean.

    Mutant: cut at zero after the mean -> red in the column with cold lower layers."""
    mesh, c = _mesh(), (0.00762, 0.00129)
    np.testing.assert_array_equal(_scalar(mesh, np.full(6, -1.8), 70.0, params=c)[0], 0.0)
    f = lambda x: 0.00762 * x + 0.00129 * x * x
    want = (10 * f(5.0) + 15 * f(4.0) + 25 * f(3.0) + 20 * f(2.0)) / 70.0
    np.testing.assert_allclose(_scalar(mesh, T, 70.0, params=c)[0], want, rtol=1e-13)
    kelvin, _ = _scalar(mesh, T + 273.15, 70.0, params=c, offset=273.15)
    np.testing.assert_allclose(kelvin, want, rtol=0, atol=1e-12)
    cold = np.array([5.0, 4.0, -1.8, -1.8, -1.8, -1.8])
    np.testing.assert_allclose(_scalar(mesh, cold, 70.0, params=c)[0],
                               (10 * f(5.0) + 15 * f(4.0)) / 70.0, rtol=1e-13)


@pytest.mark.parametrize("method", ["barycentric", "nearest"])
def test_nan_only_where_used(method):
    """A missing value from 100 to 200 m matters only to a draft that reaches it.

    Mutant: the layers below the draft read too -> red."""
    x = np.where(np.arange(6) == 4, np.nan, T)
    value, ok = _scalar(_mesh(), x, 70.0, method=method)
    np.testing.assert_allclose(value, 225.0 / 70.0, rtol=1e-13)
    np.testing.assert_array_equal(ok, 1.0)
    value, ok = _scalar(_mesh(), x, 150.0, method=method)
    np.testing.assert_array_equal(value, 0.0)
    np.testing.assert_array_equal(ok, 0.0)


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_levels_cut(layout, declared):
    """Five of six layers read: the same mean down to 200 m, nothing below, whether the level
    table of the mesh is cut (``mode.max_levels``) or not.  A column that ends in the last
    layer read keeps its bed below that layer's interface.

    Mutants: no cut -> the sixth layer is read, an index error without compilation; the last
    wet layer counted on the cut table -> red (the value of the fifth layer held to 300 m)."""
    class Mode:
        Fdrift3D, max_levels = True, 6

    mesh = _mesh(400.0, last=5 if declared else None)
    lon, lat = _points(50, seed=6)
    depth = np.linspace(1.0, 200.0, 50)
    full = _uv(mesh, layout, U, depth, lon=lon, lat=lat)
    for cut in (False, True):
        if cut:
            _apply_max_levels(mesh, Mode)
            assert mesh.sigma.size == 6
        table = column_table(mesh, layout, 5)
        assert table.last.max() == 4 and table.last.dtype == np.int32
        np.testing.assert_array_equal(table.bed, 200.0)
        for a, b in zip(_uv(mesh, layout, U[:5], depth, n_layers=5, lon=lon, lat=lat), full):
            assert_bitwise(a, b)
        u_top, _, u_anom, _, _ = _uv(mesh, layout, U[:5], 300.0, n_layers=5)
        np.testing.assert_allclose(u_top + u_anom, 21.75 / 300.0, rtol=1e-13)
        value, _ = _scalar(mesh, T[:5], 300.0, n_layers=5)
        np.testing.assert_allclose(value, (225.0 + 60.0 + 200.0) / 300.0, rtol=1e-13)

    ends = _mesh(210.0, last=4)
    np.testing.assert_array_equal(column_table(ends, layout, 5).bed, 210.0)


def test_last_wet_layer_healpix_and_ascii():
    """Scalars continued downward by the reader, or no level metadata at all: the last wet layer
    follows from the bed, for the elements from their shallowest vertex.

    Mutant: no limits of the scalars taken for "no bed" -> red."""
    u = np.where(np.arange(6) >= 3, 9.0, U)                  # 9 m/s below the bed
    for metadata in ({"scalars_filled_down": True}, {}):
        mesh = _mesh(60.0)                                   # above the mid-depth at 75 m
        mesh.metadata = dict(metadata)
        assert (_bed_columns(mesh) is None) == bool(metadata)
        for layout in LAYOUTS:
            table = column_table(mesh, layout, 6)
            np.testing.assert_array_equal(table.last, 2)
            np.testing.assert_array_equal(table.bed, 60.0)
            u_top, _, u_anom, _, _ = _uv(mesh, layout, u, 70.0)
            np.testing.assert_allclose(u_top + u_anom, (3.0 + 3.75 + 35 * 0.20) / 70.0, rtol=1e-13)

    mesh = _mesh(400.0)
    mesh.depth[[0, -1]] = 60.0, 20.0
    mesh.elem_nodes = np.hstack([mesh.elem_nodes, np.full((mesh.n_elements, 1), -1)])
    table = column_table(mesh, "element", 6)                 # a pad is no vertex
    has = lambda n: (mesh.elem_nodes == n).any(axis=1)
    want = np.where(has(0), 60.0, np.where(has(mesh.n_nodes - 1), 20.0, 400.0))
    np.testing.assert_array_equal(table.bed, want)
    np.testing.assert_array_equal(table.last, np.select([want == 60, want == 20], [2, 1], 5))


def test_no_value():
    """Zero with ``ok`` 0 for particles not asked for and outside the mesh."""
    mesh = _mesh()
    lon, lat = np.array([5.1, 5.1, 9.0]), np.array([5.2, 5.2, 5.0])
    depth, sel = np.full(3, 70.0), np.array([True, False, True])
    x = np.repeat(T[:, None], mesh.n_nodes, axis=1)
    out = column_uv(mesh, column_table(mesh, "node", 6), "node", _six(x), 0.0, 0.0, lon, lat,
                    depth, sel)
    out += column_scalar_mean(mesh, column_table(mesh, "node", 6), x, x, 0.0, lon, lat, depth,
                              sel, method="barycentric")
    for a in out:
        np.testing.assert_array_equal(a[1:], 0.0)
        assert a[0] != 0.0


def test_refusals():
    mesh = _mesh()
    with pytest.raises(ValueError, match="layout"):
        column_table(mesh, "edge", 6)
    with pytest.raises(ValueError, match="n_layers"):
        column_table(mesh, "node", 0)
    with pytest.raises(ValueError, match="leastsq"):
        _scalar(mesh, T, 70.0, method="leastsq")


def test_threads():
    """One and four threads, single and double precision: the same bytes."""
    numba = pytest.importorskip("numba")
    mesh = _mesh(n=12)
    rng = np.random.default_rng(8)
    mesh.depth[:] = rng.uniform(20.0, 400.0, mesh.n_nodes)
    lon, lat = _points(2000, seed=9)
    depth, sel = rng.uniform(0.0, 450.0, 2000), rng.random(2000) < 0.9

    def evaluate(dtype):
        out = ()
        for layout in LAYOUTS:
            fields = [f.astype(dtype) for f in single[layout]]
            out += column_uv(mesh, column_table(mesh, layout, 6), layout, fields, 0.3, 0.6,
                             lon, lat, depth, sel)
        x = single["node"]
        return out + column_scalar_mean(
            mesh, column_table(mesh, "node", 6), x[0].astype(dtype), x[1].astype(dtype), 0.4,
            lon, lat, depth, sel, method="barycentric", params=(0.1, 0.2))

    single = {layout: rng.uniform(-1, 1, (6, 6, _size(mesh, layout))).astype(np.float32)
              for layout in LAYOUTS}
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        want = evaluate(np.float32)
        numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        for dtype in (np.float32, np.float64):
            for a, b in zip(evaluate(dtype), want):
                assert_bitwise(a, b)
    finally:
        numba.set_num_threads(threads)
