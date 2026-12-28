"""3-D steps on cell sides between two records: the kernel blends the speeds and ``w`` a particle
reads, never the whole field, and every value has the bits of :func:`kelp.core.io._blend`."""
import dataclasses

import numba
import numpy as np
import pytest

import kelp.core.io as kio
import kelp.numerics.side_velocity as sv
from kelp.core.io import LazyLerpField, VelocityField
from kelp.core.particles import make_state
from kelp.numerics import integrators as I
from kelp.numerics import varying_kh
from kelp.numerics.diffusion import DiffusionStepArgs
from kelp.readers._kh import kh_columns
from tests import _terrain_case as terrain
from tests._moving_layers import _box

DT = 1800.0
TO_NEXT = 3000.0


def _records(mesh, stretch=False, dtype=np.float64, uv_vertical="layer", n=2):
    """``n`` records of random speeds; closed sides and the levels below the floor stay at 0."""
    rng = np.random.default_rng(7)
    s = mesh.sides
    k = s.vertical.n_layers
    out = []
    for _ in range(n):
        u = np.where(np.arange(k)[:, None] < s.side_levels, rng.normal(0.0, 0.3, (k, s.n_sides)), 0.0)
        w = np.where(np.arange(k + 1)[:, None] < s.cell_levels,
                     rng.normal(0.0, 1e-3, (k + 1, mesh.n_elements)), 0.0)
        j = np.where(s.cell_levels > 0, rng.uniform(0.9, 1.1, mesh.n_elements), 1.0)
        out.append(VelocityField(u=u.astype(dtype), v=np.empty(0), eta=np.zeros(mesh.n_nodes),
                                 w=w.astype(dtype), uv_layout="side", uv_vertical=uv_vertical,
                                 stretch=j if stretch else None))
    return out


def _mesh(kind):
    if kind == "terrain":
        h = np.full((6, 9), 40.0) + 5.0 * np.arange(9)
        return terrain.mesh_of(terrain.grid(h))[0]
    return _box()[0]


def _cloud(mesh, p=200):
    rng = np.random.default_rng(3)
    wet = np.flatnonzero(mesh.sides.cell_levels > 0)
    e = rng.choice(wet, p)
    jitter = rng.uniform(-0.04, 0.04, (2, p))
    return make_state(mesh.elem_center_lon[e] + jitter[0], mesh.elem_center_lat[e] + jitter[1],
                      rng.uniform(0.1, 39.0, p))


@pytest.fixture
def blended(monkeypatch):
    """The shapes of all fields that were blended whole."""
    shapes, real = [], kio._blend
    monkeypatch.setattr(kio, "_blend", lambda a, b, alpha: shapes.append(a.shape) or real(a, b, alpha))
    return shapes


def _same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    assert a.dtype == b.dtype
    np.testing.assert_array_equal(a.view(f"u{a.itemsize}"), b.view(f"u{b.itemsize}"))


@pytest.mark.parametrize("scheme", ["euler", "rk2", "rk4"])
def test_a_step_blends_no_whole_speeds(scheme, blended):
    """Mutants: a stage made by ``VelocityField.lerp``; one reader of ``u`` or ``w`` of a lazy field."""
    mesh = _mesh("zlevel")
    a, b = _records(mesh, stretch=True)
    kick = DiffusionStepArgs(scheme="uniform", kh_x=10.0, kh_y=10.0, seed=1, real_id=0, step_i=0,
                             az_enabled=True, az_const=1e-3)
    out = sv.side_step_3d(_cloud(mesh), LazyLerpField(a, b, 0.4), mesh, DT, 1.0, scheme,
                          {"vel_next": b, "dt_to_next": TO_NEXT, "diffusion": kick})
    assert out.alive_mask.any()
    assert a.u.shape not in blended and a.w.shape not in blended
    assert a.stretch.shape in blended


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("uv_vertical", ["layer", "layer_linear"])
@pytest.mark.parametrize("alpha, c", [(0.0, 1e-9), (1e-9, 1 / 3), (1 / 3, 0.5), (1 - 1e-9, 0.7)])
def test_a_value_has_the_bits_of_the_blended_field(alpha, c, uv_vertical, dtype):
    """Start of a step, a later stage, and a later stage of a step that starts on a record.
    Mutants: ``a + alpha * (b - a)``; weights or products in float32; the partner of the start used for
    the stage."""
    mesh = _mesh("zlevel")
    a, b, d = _records(mesh, dtype=dtype, uv_vertical=uv_vertical, n=3)
    a.u[1, ::7], b.w[2, ::5], d.u[0, ::11] = np.nan, np.nan, -0.0
    st = _cloud(mesh)
    e, ok, nn = sv.locate_cells(mesh, st.lon, st.lat)
    s = sv.level_coord(mesh, e, ok, z=st.z)

    def read(field):
        return sv.interp_side_velocity_3d(st.lon, st.lat, s, ok, mesh, field, nn, -1.0, elems=e)

    start = a.lerp(b, alpha)
    pairs = [(LazyLerpField(a, b, alpha), start),
             (LazyLerpField(LazyLerpField(a, b, alpha), d, c), start.lerp(d, c)),
             (LazyLerpField(a, d, c), a.lerp(d, c))]
    for lazy, whole in pairs:
        for got, want in zip(read(lazy), read(whole)):
            _same(got, want)


def test_a_field_that_was_blended_is_read_as_it_is(blended):
    """What another reader has already blended is not blended again at every point, and the
    values are the same."""
    mesh = _mesh("zlevel")
    a, b = _records(mesh)
    lazy = LazyLerpField(a, b, 0.4)
    lazy.u
    del blended[:]
    f = sv._point_values(lazy, "u")
    assert f[0].base is lazy.u or f[0] is lazy.u
    assert f[1].size == 0 and not blended


@pytest.mark.parametrize("time_dir", [1.0, -1.0])
@pytest.mark.parametrize("uv_vertical", ["layer", "layer_linear"])
@pytest.mark.parametrize("scheme", ["euler", "rk2", "rk4"])
@pytest.mark.parametrize("kind", ["zlevel", "moving", "terrain"])
def test_the_steps_are_those_of_the_blended_field(kind, scheme, uv_vertical, time_dir, monkeypatch):
    """Four steps up to the record, the last one ends on it.  The other way blends all fields whole
    before the kernel."""
    mesh = _mesh(kind)
    records = _records(mesh, stretch=kind == "moving", uv_vertical=uv_vertical)
    first, target = records if time_dir > 0 else records[::-1]

    def march():
        st = _cloud(mesh)
        for i in range(4):
            vel = first if i == 0 else LazyLerpField(
                *records, i / 4 if time_dir > 0 else 1 - i / 4)
            st = sv.side_step_3d(st, vel, mesh, DT, time_dir, scheme,
                                 {"vel_next": target, "dt_to_next": (4 - i) * DT})
        return st

    new = march()
    points = sv._point_values
    monkeypatch.setattr(sv, "_point_values", lambda vel, name: points(
        vel if not isinstance(vel, LazyLerpField) else vel.materialize(), name))
    old = march()
    assert new.alive_mask.sum() > 50
    for name in ("lon", "lat", "z", "u", "v", "w", "status"):
        _same(getattr(new, name), getattr(old, name))


def test_a_lazy_field_of_a_lazy_field(blended):
    """The blend of a blend is checked and probed without blending."""
    mesh = _mesh("zlevel")
    a, b, d = _records(mesh, stretch=True, n=3)
    lazy = LazyLerpField(LazyLerpField(a, b, 0.4), d, 0.3)
    assert I._is_3d(lazy) and I._probe_field(lazy, "u") is a.u and not blended
    want = a.lerp(b, 0.4).lerp(d, 0.3)
    for name in ("u", "w", "eta", "stretch"):
        _same(getattr(lazy, name), getattr(want, name))
    with pytest.raises(ValueError, match="u shape mismatch"):
        LazyLerpField(LazyLerpField(a, b, 0.4), dataclasses.replace(d, u=d.u[:, 1:]), 0.3)


def test_the_checks_look_through_a_lazy_field(blended):
    """Records that do not go together are refused before anything is blended, also below a lazy parent.  Mutants:
    one of the checks of ``LazyLerpField`` left out; Kh of a blend that has none answered with that of its first
    record."""
    mesh = _mesh("zlevel")
    a, b, d = _records(mesh, stretch=True, n=3)
    kh = {"kh_zonal": np.ones(4), "kh_meridional": np.ones(4)}
    more = {"az": np.ones((3, 4)), "scalars": {"T": np.ones(4)}, "kh_layout": "element", **kh}
    a, b, d = (dataclasses.replace(x, **more) for x in (a, b, d))
    for change, text in (({"az": np.ones((2, 4))}, "az shape"), ({"stretch": d.stretch[1:]}, "stretch shape"),
                         ({"kh_layout": "node"}, "kh_layout mismatch"), ({"scalars": {"S": np.ones(4)}}, "key mismatch"),
                         ({"scalars": {"T": np.ones(5)}}, "'T'] shape")):
        with pytest.raises(ValueError, match=text):
            LazyLerpField(LazyLerpField(a, b, 0.4), dataclasses.replace(d, **change), 0.3)
    none = LazyLerpField(a, dataclasses.replace(b, kh_zonal=None, kh_meridional=None, kh_layout=None), 0.4)
    assert I._probe_field(none, "kh_zonal") is None
    assert LazyLerpField(none, dataclasses.replace(d, kh_layout="node"), 0.3).kh_zonal is None and not blended


def test_one_point_of_the_surface(blended):
    """``interp_side_single`` reads speeds of the surface, of all layers and between two records.  Mutants: the
    array handed on with its two dimensions; the lazy field blended whole; no speeds."""
    mesh = _mesh("zlevel")
    a, b = _records(mesh)
    st = _cloud(mesh, 20)
    e, ok, nn = sv.locate_cells(mesh, st.lon, st.lat)

    def points(field):
        return np.array([sv.interp_side_single(x, y, 0, mesh, field, n) for x, y, n in zip(st.lon, st.lat, nn)])

    def surface(x, u):
        return dataclasses.replace(x, u=u, w=None)
    want = points(surface(a.lerp(b, 0.4), a.lerp(b, 0.4).u[0]))
    del blended[:]
    assert ok.all() and np.abs(want[:, :2]).min() > 0
    _same(points(LazyLerpField(a, b, 0.4)), want)
    _same(points(surface(a, a.u[:1])), points(surface(a, a.u[0])))
    assert not blended


@pytest.mark.parametrize("dtype, shared", [(np.float64, False), (np.float32, False), (np.float32, True)])
def test_the_kernel_is_compiled_once(dtype, shared):
    """One, two or three records are of one type for Numba.  Mutant: an empty array of another type, or one that
    can be written where the records cannot, in the place of a record that is not there."""
    mesh = _mesh("zlevel")
    a, b, d = _records(mesh, dtype=dtype, n=3)
    for x in (a, b, d):
        x.u.flags.writeable = not shared
    fields = (a, LazyLerpField(a, d, 0.3), LazyLerpField(LazyLerpField(a, b, 0.4), d, 0.3))
    assert len({numba.typeof(sv._point_values(f, "u")) for f in fields}) == 1


def test_the_two_stages_in_the_middle_share_what_they_blend(blended):
    """RK4 with moving layers.  Mutant: a view of its own for each stage."""
    mesh = _mesh("zlevel")
    a, b = _records(mesh, stretch=True)
    stages = I._make_stage_vels(a, b, TO_NEXT, DT, (0.0, 0.5, 0.5, 1.0), lazy=True)
    for s in stages:
        s.stretch
    assert len(blended) == 2


def test_only_the_diffusivity_is_blended(blended, monkeypatch):
    """``hastings1970`` with ``var_kh`` beside sampled variables: the values are those of the blended record.
    Mutant: ``vel.scalars``."""
    monkeypatch.setattr(varying_kh, "_blend", lambda *args: kio._blend(*args), raising=False)
    mesh = _mesh("zlevel")
    a, b, d = _records(mesh, n=3)
    shape = (mesh.sides.vertical.n_layers, mesh.n_elements)
    a, b, d = (dataclasses.replace(x, scalars={n: np.random.default_rng(k + i).random(shape) for i, n in
                                               enumerate(("Kh", "T"))}) for k, x in zip((1, 5, 9), (a, b, d)))
    args = DiffusionStepArgs("hastings1970", 0.0, 0.0, 1, 0, 0, var_kh="Kh", kh_columns=kh_columns(mesh))
    want = a.lerp(b, 0.4).lerp(d, 0.3).scalars["Kh"]
    del blended[:]
    _same(varying_kh._Diffusivity(args, LazyLerpField(LazyLerpField(a, b, 0.4), d, 0.3)).field, want)
    assert blended == [shape] * 2
