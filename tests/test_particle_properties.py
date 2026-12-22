"""Per-particle properties: ``kelp.core.properties`` and ``ParticleState.extras``.

A property is a named ``(P,)`` array declared by a ``PropertySpec``; a state
carries its properties in ``extras``, a read-only mapping with sorted keys,
through ``replace``, ``subset`` and ``snapshot`` and through every step
function, and updates them only through ``with_extras``.

Each test names in its docstring the faulty implementation it turns red.
"""
import copy
import dataclasses
import pickle

import numpy as np
import pytest

from kelp.core import properties as props
from kelp.core.particles import ParticleState, make_state
from kelp.core.properties import (
    CORE_RESTART_NAMES, PROPERTY_DTYPES, RESERVED_NAMES, RESTART_EXTRA_PREFIX,
    WET_STREAK, Extras, PropertySpec, build_extras, check_property_specs,
    restart_variable)


def _extras_equal(a, b) -> bool:
    """Two property mappings hold the same keys in the same order and, per
    key, arrays of the same dtype and values (never ``a == b``: comparing
    arrays longer than one inside a mapping raises)."""
    if list(a) != list(b):
        return False
    return all(np.asarray(a[k]).dtype == np.asarray(b[k]).dtype
               and np.array_equal(a[k], b[k]) for k in a)


def _two_props(n=4):
    return {"tracer_age": np.arange(n, dtype=np.int32) * 3 + 1,
            "dose": np.linspace(0.25, 2.0, n)}


def _state_with_props(n=4):
    st = make_state(np.linspace(1.0, 2.0, n), np.linspace(3.0, 4.0, n))
    return st.replace(extras=Extras(_two_props(n)))


# ---------------------------------------------------------------------------
# PropertySpec and its checks
# ---------------------------------------------------------------------------

def test_module_constants():
    assert PROPERTY_DTYPES == ("float64", "float32", "int64", "int32", "int8", "uint8")
    assert RESTART_EXTRA_PREFIX == "restart_extra_"
    assert CORE_RESTART_NAMES == {"wet_streak": "restart_wet_streak"}
    assert restart_variable("wet_streak") == "restart_wet_streak"
    assert restart_variable("dose") == "restart_extra_dose"
    assert WET_STREAK.name == "wet_streak" and WET_STREAK.dtype == "int32"
    assert WET_STREAK.initial == 0 and WET_STREAK.shape_tail == ()


@pytest.mark.parametrize("spec,match", [
    (PropertySpec("Dose", "float64"), "name"),
    (PropertySpec("1dose", "float64"), "name"),
    (PropertySpec("dose-2", "float64"), "name"),
    (PropertySpec("d" * 49, "float64"), "name"),
    (PropertySpec("", "float64"), "name"),
    (PropertySpec("lon", "float64"), "reserved"),
    (PropertySpec("vel_w", "float64"), "reserved"),
    (PropertySpec("wet_streak", "int32"), "reserved"),
    (PropertySpec("restart_dose", "float64"), "restart_"),
    (PropertySpec("dose", "float16"), "dtype"),
    (PropertySpec("dose", "bool"), "dtype"),
    (PropertySpec("dose", "float64", shape_tail=(3,)), "shape_tail"),
])
def test_spec_checks(spec, match):
    """Each refusal of ``check_property_specs`` names the property and the
    rule; valid specs come back sorted by name."""
    with pytest.raises(ValueError, match=match) as err:
        check_property_specs([spec])
    assert repr(spec.name) in str(err.value) or spec.name == ""


def test_spec_checks_duplicate_and_order():
    with pytest.raises(ValueError, match="'dose'.*more than once"):
        check_property_specs([PropertySpec("dose", "float64"),
                              PropertySpec("dose", "int32")])
    got = check_property_specs([PropertySpec("zeta", "int8"),
                                PropertySpec("alpha", "float32"),
                                PropertySpec("mid_1", "uint8")])
    assert isinstance(got, tuple)
    assert [s.name for s in got] == ["alpha", "mid_1", "zeta"]
    assert check_property_specs([]) == ()
    longest = PropertySpec("d" * 48, "float64")
    assert check_property_specs([longest]) == (longest,)


_REFUSED = ([(d, v) for d in PROPERTY_DTYPES for v in (True, np.bool_(False))]
            + [("int8", 300), ("int8", -129), ("int8", 1.5), ("int8", float("nan")),
               ("uint8", -1), ("int64", float("inf")), ("int64", np.int64(2) ** 62),
               ("float32", 1e40), ("float32", float("nan")), ("float32", float("inf"))])
_ACCEPTED = [("float32", 0.1), ("int8", -128), ("int8", 127.0), ("uint8", 255),
             ("float64", -0.0), ("int64", np.int64(2) ** 53), ("float64", np.float32(1.5))]


@pytest.mark.parametrize("dtype,value", _REFUSED,
                         ids=[f"{d}-{v!r}" for d, v in _REFUSED])
def test_initial_rule_refused(dtype, value):
    """Refused ``initial`` values.  Faulty rules that turn this red: no bool
    check (``True`` for ``int32``); float overflow checked only before the
    cast (``1e40`` for ``float32``)."""
    with pytest.raises(ValueError, match=r"'p'.*initial") as err:
        check_property_specs([PropertySpec("p", dtype, initial=value)])
    assert dtype in str(err.value)


@pytest.mark.parametrize("dtype,value", _ACCEPTED,
                         ids=[f"{d}-{v!r}" for d, v in _ACCEPTED])
def test_initial_rule_accepted(dtype, value):
    """Accepted ``initial`` values.  Faulty rule that turns this red: floats
    required to be exactly representable (``0.1`` for ``float32``).  Integer properties are
    built unwritten: an integer written per record may not start at its dtype's fill
    (``uint8`` 255, ``tests/test_update_state_contract.py``)."""
    spec = PropertySpec("p", dtype, initial=value, to_write=np.dtype(dtype).kind == "f")
    assert check_property_specs([spec]) == (spec,)


def test_spec_fields():
    """The dataclass holds exactly the fourteen fields with a consumer: a field
    whose behaviour no code performs is not added by accident (``scope``,
    ``flags`` and ``comment``: the per-trajectory variables of the writer;
    ``restart``: the checkpoint and restart writers; ``initial_from``: the
    start values of a run; ``reset``: the start values of a step)."""
    assert [f.name for f in dataclasses.fields(PropertySpec)] == [
        "name", "dtype", "shape_tail", "initial", "units", "standard_name", "long_name",
        "to_write", "scope", "flags", "comment", "restart", "initial_from",
        "reset"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        WET_STREAK.initial = 1


def test_reserved_names_cover_writer_schema():
    """Every name the trajectory writer reserves is reserved for a property.
    Faulty set that turns this red: ``vel_w`` left out."""
    from kelp import writers
    assert writers._RESERVED_VAR_NAMES <= RESERVED_NAMES
    assert "wet_streak" in RESERVED_NAMES
    for name in ("release_step", "nearest_node", "u", "v", "w", "elem", "age"):
        assert name in RESERVED_NAMES


def test_core_module_does_not_import_the_writers():
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(props))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add(("." * node.level) + (node.module or ""))
    assert imported <= {"__future__", "dataclasses", "re", "typing", "numpy"}, imported


# ---------------------------------------------------------------------------
# Extras
# ---------------------------------------------------------------------------

def test_extras_mapping():
    """Read-only, keys sorted whatever the input order, picklable and
    deep-copyable.  Faulty type that turns this red: a plain ``dict``
    (item assignment works, insertion order kept)."""
    a, b = np.arange(3, dtype=np.int32), np.array([0.5, 1.5, -2.0])
    ex = Extras({"zeta": a, "alpha": b})
    assert list(ex) == ["alpha", "zeta"]
    assert list(ex.keys()) == ["alpha", "zeta"]
    assert len(ex) == 2 and "zeta" in ex and "beta" not in ex
    assert ex["zeta"] is a
    with pytest.raises(TypeError):
        ex["zeta"] = b
    with pytest.raises(TypeError):
        del ex["zeta"]
    assert not hasattr(ex, "update") and not hasattr(ex, "pop")
    for other in (pickle.loads(pickle.dumps(ex)), copy.deepcopy(ex)):
        assert isinstance(other, Extras)
        assert _extras_equal(other, ex)
        assert other["zeta"].dtype == np.int32
    assert Extras() == {} and len(Extras()) == 0 and not Extras()
    assert _extras_equal(Extras([("b", a), ("a", b)]), ex.__class__({"a": b, "b": a}))
    with pytest.raises(TypeError, match="str"):
        Extras({1: a})


# ---------------------------------------------------------------------------
# ParticleState.extras
# ---------------------------------------------------------------------------

def test_state_default_empty():
    """A state built without properties has an empty mapping, keeps it
    through ``replace`` and has no ``extras`` in its snapshot.  Faulty
    ``snapshot`` that turns this red: the key always added."""
    st = make_state(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    assert isinstance(st.extras, Extras) and st.extras == {}
    st2 = st.replace(lon=st.lon + 1.0)
    assert st2.extras is st.extras
    assert "extras" not in st.snapshot()
    assert "extras" not in st.subset([0]).snapshot()
    # given a plain mapping, the state normalises it
    st3 = st.replace(extras={"b": np.zeros(2), "a": np.ones(2, np.int8)})
    assert isinstance(st3.extras, Extras) and list(st3.extras) == ["a", "b"]
    # positional construction (the 14 fields before ``extras``) still works
    st4 = ParticleState(st.lon, st.lat, st.z, st.status, st.nearest_node)
    assert st4.extras == {}
    assert [f.name for f in dataclasses.fields(ParticleState)][-1] == "extras"


def test_state_carries_extras():
    """``replace`` keeps the same arrays, ``subset`` slices each,
    ``snapshot`` copies.  Faulty implementations that turn this red:
    ``replace`` without ``extras`` (its field dict), ``subset`` that does
    not slice (the length check fires)."""
    st = _state_with_props(4)
    want = _two_props(4)
    moved = st.replace(lon=st.lon + 1.0, status=st.status.copy())
    assert moved.extras is st.extras
    assert moved.extras["dose"] is st.extras["dose"]
    sub = st.subset(np.array([3, 1]))
    assert list(sub.extras) == ["dose", "tracer_age"]
    assert sub.extras["tracer_age"].tolist() == [10, 4]
    assert sub.extras["tracer_age"].dtype == np.int32
    np.testing.assert_array_equal(sub.extras["dose"], want["dose"][[3, 1]])
    msk = st.subset(np.array([True, False, True, False]))
    assert msk.extras["tracer_age"].tolist() == [1, 7]
    sl = st.subset(slice(1, 3))
    assert sl.extras["tracer_age"].tolist() == [4, 7]
    sl.extras["tracer_age"][0] = 99                      # a copy, not a view
    assert st.extras["tracer_age"][1] == 4
    snap = st.snapshot()
    assert sorted(snap["extras"]) == ["dose", "tracer_age"]
    assert _extras_equal(Extras(snap["extras"]), st.extras)
    assert snap["extras"]["dose"] is not st.extras["dose"]


def test_with_extras():
    """Replaces only the named key; the old state is unchanged.  Faulty
    implementation that turns this red: an in-place ``np.copyto`` into the
    old array."""
    st = _state_with_props(4)
    old_age = st.extras["tracer_age"]
    old_vals = old_age.copy()
    new_age = np.full(4, 5, dtype=np.int32)
    st2 = st.with_extras(tracer_age=new_age)
    assert st2 is not st
    assert st2.extras["tracer_age"].tolist() == [5] * 4
    assert st2.extras["dose"] is st.extras["dose"]
    assert st.extras["tracer_age"] is old_age
    np.testing.assert_array_equal(old_age, old_vals)
    assert list(st2.extras) == ["dose", "tracer_age"]
    assert st2.lon is st.lon
    with pytest.raises(ValueError, match="'other'"):
        st.with_extras(other=np.zeros(4))
    with pytest.raises(ValueError, match="'tracer_age'.*dtype"):
        st.with_extras(tracer_age=np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError, match="'tracer_age'.*shape"):
        st.with_extras(tracer_age=np.zeros(3, dtype=np.int32))
    assert st.with_extras().extras is st.extras or _extras_equal(st.with_extras().extras,
                                                                 st.extras)


def test_length_check():
    """An ``extras`` array of another length than the particles, or not 1-D,
    is refused at construction, naming the property."""
    st = make_state(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="'dose'.*length"):
        st.replace(extras={"dose": np.zeros(2)})
    with pytest.raises(ValueError, match="'dose'.*length"):
        st.replace(extras={"dose": np.zeros((3, 2))})
    with pytest.raises(ValueError, match="'dose'.*length"):
        ParticleState(st.lon, st.lat, st.z, st.status, st.nearest_node,
                      extras={"dose": np.zeros(4)})


def test_build_extras():
    """Initial fill, given arrays copied, refusals: an undeclared given key,
    a declared property missing on a resume, a given array of another dtype
    or length."""
    specs = check_property_specs([PropertySpec("dose", "float32", initial=0.1),
                                  PropertySpec("count", "uint8", initial=7)])
    fresh = build_extras(specs, 3, given={}, resumed=False)
    assert list(fresh) == ["count", "dose"]
    assert fresh["count"].dtype == np.uint8 and fresh["count"].tolist() == [7] * 3
    assert fresh["dose"].dtype == np.float32
    np.testing.assert_array_equal(fresh["dose"], np.full(3, np.float32(0.1)))
    given = {"dose": np.array([1.0, 2.0, 3.0], dtype=np.float32)}
    got = build_extras(specs, 3, given=given, resumed=False)
    assert got["dose"] is not given["dose"]
    np.testing.assert_array_equal(got["dose"], given["dose"])
    given["dose"][0] = -1.0
    assert got["dose"][0] == 1.0
    assert got["count"].tolist() == [7] * 3
    with pytest.raises(ValueError, match="'stray'.*not declared"):
        build_extras(specs, 3, given={"stray": np.zeros(3)}, resumed=False)
    with pytest.raises(ValueError, match="'count'.*missing"):
        build_extras(specs, 3, given=given, resumed=True)
    both = dict(given, count=np.array([1, 2, 3], dtype=np.uint8))
    assert build_extras(specs, 3, given=both, resumed=True)["count"].tolist() == [1, 2, 3]
    with pytest.raises(ValueError, match="'dose'.*dtype"):
        build_extras(specs, 3, given={"dose": np.zeros(3)}, resumed=False)
    with pytest.raises(ValueError, match="'dose'.*length"):
        build_extras(specs, 3, given={"dose": np.zeros(2, np.float32)}, resumed=False)
    # the result fits a state of that many particles
    st = make_state(np.zeros(3), np.zeros(3)).replace(extras=fresh)
    assert list(st.extras) == ["count", "dose"]


# ---------------------------------------------------------------------------
# every step function carries extras
# ---------------------------------------------------------------------------

def _grid3x3(depth=0.0, sigma=None):
    """The canonical 3x3-node mesh (8 triangles) centred at (5, 5)."""
    from kelp.core.mesh import Mesh, build_node_to_elems, build_search
    gx, gy = np.meshgrid([4.0, 5.0, 6.0], [4.0, 5.0, 6.0])
    lon, lat = gx.ravel().astype(np.float64), gy.ravel().astype(np.float64)
    elems = []
    for j in range(2):
        for i in range(2):
            n0 = j * 3 + i
            elems += [[n0, n0 + 1, n0 + 3], [n0 + 1, n0 + 4, n0 + 3]]
    en = np.array(elems, dtype=np.int32)
    n2e, cnt = build_node_to_elems(9, en)
    kw = {} if sigma is None else {"sigma": np.asarray(sigma, dtype=np.float64)}
    mesh = Mesh(name="g3", nodes_lon=lon, nodes_lat=lat,
                depth=np.full(9, float(depth)), elem_nodes=en,
                elem_center_lon=np.array([lon[e].mean() for e in en]),
                elem_center_lat=np.array([lat[e].mean() for e in en]),
                node_to_elems=n2e, node_to_elems_count=cnt, **kw)
    build_search(mesh)
    return mesh


def _vel2d(mesh, layout, scale=1.0):
    from kelp.core.io import VelocityField
    if layout == "node":
        x, y = mesh.nodes_lon, mesh.nodes_lat
        kw = {"uv_layout": "node"}
    else:
        x, y = mesh.elem_center_lon, mesh.elem_center_lat
        kw = {}
    u = scale * (0.3 + 0.05 * (x - 5.0) - 0.02 * (y - 5.0))
    return VelocityField(u=u, v=0.5 * u, eta=np.zeros(mesh.n_nodes), **kw)


def _vel3d(mesh, layout, scale=1.0):
    from kelp.core.io import VelocityField
    K = mesh.sigma.shape[0]
    if layout == "node":
        x, kw = mesh.nodes_lon, {"uv_layout": "node"}
    else:
        x, kw = mesh.elem_center_lon, {}
    base = scale * (0.3 + 0.05 * (x - 5.0))
    u = np.vstack([base * (1.0 + 0.1 * k) for k in range(K - 1)])
    w = np.full((K, mesh.n_nodes), 1e-4)
    return VelocityField(u=u, v=0.5 * u, eta=np.zeros(mesh.n_nodes), w=w, **kw)


def _props_state(lon, lat, z=None, nearest_node=None):
    """A state with two properties, attached by the last ``replace`` (so a
    ``replace`` that drops them cannot hide in the case's own set-up)."""
    st = make_state(np.asarray(lon, float), np.asarray(lat, float),
                    None if z is None else np.asarray(z, float))
    n = st.n_particles
    if nearest_node is not None:
        st = st.replace(nearest_node=np.asarray(nearest_node, np.int32))
    return st.replace(failure_reason=np.zeros(n, np.int8),
                      extras=Extras({"tracer_age": np.arange(n, dtype=np.int32) + 11,
                                     "dose": np.linspace(0.5, 1.5, n)}))


def _diffusion():
    from kelp.numerics.diffusion import DiffusionStepArgs
    return DiffusionStepArgs(scheme="uniform", kh_x=10.0, kh_y=10.0,
                             seed=3, real_id=0, step_i=2)


#: (step, path): 2-D element leastsq fused / unfused, 2-D node barycentric with
#: and without the next record (fused time-aware / unfused), 3-D z-level element
#: leastsq and node barycentric (fused 3-D time-aware), each also with diffusion
#: where the step supports it; NEMO C-grid 2-D; RK45 on 2-D element leastsq.
_PATHS = []
for _step in ("euler", "rk2", "rk4"):
    for _path in ("2d-leastsq-fused", "2d-leastsq-unfused", "2d-bary-tinterp",
                  "2d-bary-unfused", "3d-leastsq", "3d-bary-tinterp", "nemo-cgrid"):
        for _diff in (False, True):
            if _path == "nemo-cgrid" and _diff:
                continue
            _PATHS.append((_step, _path, _diff))
_PATHS += [("rk45", "2d-leastsq-fused", False), ("rk45", "2d-leastsq-unfused", False)]


def _nemo_case():
    from kelp.core.io import VelocityField
    from kelp.readers.nemo._mesh import build_nemo_cgrid_mesh
    from tests.test_nemo_cgrid import D, _faces, _grid, _nearest, _widths
    ny = nx = 8
    (flon, flat), _ = _grid(ny, nx)
    tmask = np.ones((ny, nx))
    u, v = _faces(flon, flat, tmask, vx=0.4, vy=0.2)
    e2u, e1v = _widths(flon, flat)
    mesh = build_nemo_cgrid_mesh(flon, flat, tmask, e2u=e2u, e1v=e1v)
    vel = VelocityField(u=u.ravel(), v=v.ravel(), eta=np.zeros(mesh.n_nodes),
                        uv_layout="nemo_cgrid")
    pts = [(3.3 * D, 3.4 * D), (4.6 * D, 2.7 * D), (2.2 * D, 5.1 * D)]
    st = _props_state([p[0] for p in pts], [p[1] for p in pts],
                      nearest_node=[_nearest(mesh, *p) for p in pts])
    return st, vel, mesh, 600.0, {"uv_interp": "nemo_cgrid"}


def _case(path):
    lon, lat = [4.6, 5.3, 4.9], [4.7, 5.2, 5.4]
    if path.startswith("2d"):
        mesh = _grid3x3()
        layout = "node" if "bary" in path else "element"
        vel = _vel2d(mesh, layout)
        kw = {"uv_interp": "barycentric" if "bary" in path else "leastsq"}
        if path == "2d-bary-tinterp":
            kw.update(vel_next=_vel2d(mesh, layout, 1.2), dt_to_next=7200.0)
        return _props_state(lon, lat), vel, mesh, 1800.0, kw
    if path.startswith("3d"):
        mesh = _grid3x3(depth=100.0, sigma=[0.0, 10.0, 25.0, 50.0, 100.0])
        layout = "node" if "bary" in path else "element"
        vel = _vel3d(mesh, layout)
        kw = ({"uv_interp": "barycentric", "w_interp": "barycentric",
               "vel_next": _vel3d(mesh, layout, 1.2), "dt_to_next": 7200.0}
              if "bary" in path else {"uv_interp": "leastsq", "w_interp": "leastsq"})
        return _props_state(lon, lat, [5.0, 30.0, 60.0]), vel, mesh, 1800.0, kw
    return _nemo_case()


@pytest.mark.parametrize("step,path,diffusion", _PATHS,
                         ids=[f"{s}-{p}{'-diff' if d else ''}" for s, p, d in _PATHS])
def test_step_functions_carry_extras(step, path, diffusion, monkeypatch):
    """Every step function returns a state with the input's properties.
    Faulty implementation that turns this red on every path:
    ``ParticleState.replace`` rebuilt without ``extras``."""
    from kelp.numerics import integrators
    if path.endswith("unfused"):
        monkeypatch.setattr(integrators, "HAS_NUMBA", False)
    st, vel, mesh, dt, kw = _case(path)
    if diffusion:
        kw["diffusion"] = _diffusion()
    fn = getattr(integrators, f"{step}_step")
    want = Extras({k: v.copy() for k, v in st.extras.items()})
    assert list(want) == ["dose", "tracer_age"]
    out = fn(st, vel, mesh, dt, 1.0, **kw)
    assert np.all(out.status == 1), out.status
    assert not np.array_equal(out.lon, st.lon)          # the step did move them
    assert _extras_equal(out.extras, want)
    assert _extras_equal(st.extras, want)               # input untouched
