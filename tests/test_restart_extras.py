"""Per-particle properties in restarts: the embedded checkpoint of a
trajectory store (NetCDF and Zarr) and the standalone restart file.

The core property ``wet_streak`` keeps its 1.3.0 variable
``restart_wet_streak`` (``i4``) at its 1.3.0 place; every other property of
``state.extras`` is written as ``restart_extra_<name>`` in its own dtype,
sorted by name, after every 1.3.0 array, and listed in ``restart_optional``
after the 1.3.0 words.  ``load_restart`` attaches the listed module
properties to ``state.extras`` and returns the streak only under
``"wet_streak"``.

Each test names in its docstring the faulty implementation it turns red.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from kelp.core.particles import make_state
from kelp.core.properties import Extras
from kelp.writers import TrajectoryWriter, load_restart, write_restart_file

RESTART_DIR = Path(__file__).resolve().parent / "data" / "restart_1_3_0"

BACKENDS = ("nc", "zarr", "standalone")
EMBEDDED = ("nc", "zarr")
NETCDF = ("nc", "standalone")

#: the 1.3.0 restart arrays in the order 1.3.0 creates them, with every
#: optional one present (embedded block; the standalone file puts the three
#: scalars after the five core arrays, see ``_order_130``)
_CORE_EMBEDDED = ["restart_valid", "restart_lon", "restart_lat", "restart_z",
                  "restart_status", "restart_nearest_node", "restart_step_i",
                  "restart_file_idx"]
_CORE_STANDALONE = ["restart_lon", "restart_lat", "restart_z", "restart_status",
                    "restart_nearest_node", "restart_step_i", "restart_file_idx",
                    "restart_valid"]
_OPTIONAL_130 = ["restart_failure_reason", "restart_release_step", "restart_elem",
                 "restart_release_lon", "restart_release_lat", "restart_release_z",
                 "restart_wet_streak"]
_DTYPES_130 = {"restart_lon": "f8", "restart_lat": "f8", "restart_z": "f8",
               "restart_status": "i4", "restart_nearest_node": "i4",
               "restart_step_i": "i4", "restart_file_idx": "i4", "restart_valid": "i4",
               "restart_failure_reason": "i1", "restart_release_step": "i4",
               "restart_elem": "i4", "restart_release_lon": "f8",
               "restart_release_lat": "f8", "restart_release_z": "f8",
               "restart_wet_streak": "i4"}


def _order_130(backend):
    core = _CORE_STANDALONE if backend == "standalone" else _CORE_EMBEDDED
    return core + _OPTIONAL_130


def _full_state(n=4):
    """A state with every 1.3.0 optional array set to distinct values."""
    st = make_state(np.linspace(5.0, 5.3, n), np.linspace(4.0, 4.6, n),
                    np.linspace(1.0, 7.0, n))
    return st.replace(
        status=np.array([1, 2, 1, 0][:n], np.int32),
        nearest_node=np.arange(n, dtype=np.int32) + 3,
        failure_reason=np.array([0, 3, 0, 1][:n], np.int8),
        release_step=np.arange(n, dtype=np.int32) * 2,
        elem=np.arange(n, dtype=np.int32) + 10,
        release_lon=np.linspace(4.9, 5.2, n), release_lat=np.linspace(3.9, 4.5, n),
        release_z=np.linspace(0.5, 2.0, n))


def _path(tmp_path, backend, stem="r"):
    return str(tmp_path / (f"{stem}.zarr" if backend == "zarr" else f"{stem}.nc"))


def _write(backend, path, states, wet_streak=None):
    """Write each ``(state, step_i)`` of ``states`` as one checkpoint: all into
    one store for an embedded backend, the last one for ``standalone``."""
    if backend == "standalone":
        st, k = states[-1]
        write_restart_file(path, st, k, k + 100, wet_streak=wet_streak)
        return
    with TrajectoryWriter(path, states[0][0].n_particles) as w:
        for st, k in states:
            w.write_checkpoint(st, k, k + 100, wet_streak=wet_streak)


def _layout(backend, path):
    """``(restart variable names in file order, restart_optional words,
    {name: dtype})``.  Zarr lists its arrays by name, not by creation
    order, so only the NetCDF order is an order."""
    if backend == "zarr":
        import zarr
        g = zarr.open_group(path, mode="r")
        names = sorted(k for k in g.array_keys() if k.startswith("restart_"))
        words = str(g.attrs["restart_optional"]).split()
        dtypes = {k: np.dtype(g[k].dtype) for k in names}
        return names, words, dtypes
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        names = [k for k in ds.variables if k.startswith("restart_")]
        words = str(ds.getncattr("restart_optional")).split()
        dtypes = {k: np.dtype(ds.variables[k].dtype) for k in names}
    return names, words, dtypes


def _raw(backend, path, name):
    if backend == "zarr":
        import zarr
        return np.asarray(zarr.open_group(path, mode="r")[name][:])
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        v = ds.variables[name]
        v.set_auto_maskandscale(False)
        return np.array(v[:])


def _alpha(n, dtype="float32"):
    return Extras({"alpha": np.linspace(-1.5, 2.25, n).astype(dtype)})


# ---------------------------------------------------------------------------
# no module property: the 1.3.0 layout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", BACKENDS)
def test_no_extras_unchanged(tmp_path, backend):
    """Without module properties a checkpoint holds exactly the 1.3.0
    variables, in the 1.3.0 order, dtypes and values, with the 1.3.0
    ``restart_optional`` text.  Faulty writer that turns this red:
    ``restart_wet_streak`` created before ``restart_release_lon`` (NetCDF
    order)."""
    st = _full_state()
    wet = np.array([0, 2, 1, 5], np.int32)
    path = _path(tmp_path, backend)
    _write(backend, path, [(st, 3)], wet_streak=wet)
    names, words, dtypes = _layout(backend, path)
    want = _order_130(backend)
    if backend == "zarr":
        assert names == sorted(want)
    else:
        assert names == want
    assert words == _OPTIONAL_130
    assert dtypes == {k: np.dtype(_DTYPES_130[k]) for k in want}
    np.testing.assert_array_equal(_raw(backend, path, "restart_wet_streak"), wet)
    np.testing.assert_array_equal(_raw(backend, path, "restart_release_z"), st.release_z)
    r = load_restart(path)
    assert r["state"].extras == {}
    np.testing.assert_array_equal(r["wet_streak"], wet)


# ---------------------------------------------------------------------------
# wet_streak from the state
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", BACKENDS)
def test_wet_streak_from_state(tmp_path, backend):
    """``state.extras["wet_streak"]`` is written as ``restart_wet_streak``
    (``i4``, 1.3.0 place) when no keyword is given; a ``wet_streak=`` keyword
    wins over the state.  Faulty writer that turns this red: the state wins
    over the keyword."""
    a = np.array([4, 0, 7, 1], np.int32)
    b = np.array([9, 8, 0, 6], np.int32)
    st = _full_state().replace(extras={"wet_streak": a})
    p1 = _path(tmp_path, backend, "state")
    _write(backend, p1, [(st, 2)])
    names, words, dtypes = _layout(backend, p1)
    if backend != "zarr":
        assert names == _order_130(backend)
    assert words == _OPTIONAL_130                      # no restart_extra_wet_streak
    assert dtypes["restart_wet_streak"] == np.dtype("i4")
    np.testing.assert_array_equal(_raw(backend, p1, "restart_wet_streak"), a)
    r = load_restart(p1)
    np.testing.assert_array_equal(r["wet_streak"], a)
    assert "wet_streak" not in r["state"].extras
    p2 = _path(tmp_path, backend, "keyword")
    _write(backend, p2, [(st, 2)], wet_streak=b)
    np.testing.assert_array_equal(_raw(backend, p2, "restart_wet_streak"), b)
    np.testing.assert_array_equal(load_restart(p2)["wet_streak"], b)


# ---------------------------------------------------------------------------
# module properties round trip
# ---------------------------------------------------------------------------

def _three(n=4):
    # given out of name order: the restart order is the name order
    return {"flag": np.array([255, 0, 7, 1], np.uint8)[:n],
            "alpha": np.array([0.1, -2.5, 3.0e30, 0.0], np.float32)[:n],
            "count": np.array([2**40, -3, 0, 17], np.int64)[:n]}


@pytest.mark.parametrize("backend", BACKENDS)
def test_module_properties_roundtrip(tmp_path, backend):
    """Module properties are written as ``restart_extra_<name>`` after every
    1.3.0 array, in name order, each in its own dtype, listed last in
    ``restart_optional``; ``load_restart`` returns them in ``state.extras``
    with their dtypes, and the streak only under ``"wet_streak"``.  Faulty
    implementations that turn this red: the dtype forced to float64; the
    words not in name order; ``wet_streak`` attached to the loaded state."""
    wet = np.array([3, 1, 0, 2], np.int32)
    props = _three()
    st = _full_state().replace(extras=dict(props, wet_streak=wet))
    path = _path(tmp_path, backend)
    _write(backend, path, [(st, 5)])
    names, words, dtypes = _layout(backend, path)
    extra = ["restart_extra_alpha", "restart_extra_count", "restart_extra_flag"]
    if backend == "zarr":
        assert names == sorted(_order_130(backend) + extra)
    else:
        assert names == _order_130(backend) + extra
    assert words == _OPTIONAL_130 + extra
    for name in ("alpha", "count", "flag"):
        assert dtypes[f"restart_extra_{name}"] == props[name].dtype, name
        raw = _raw(backend, path, f"restart_extra_{name}")
        assert raw.dtype == props[name].dtype
        np.testing.assert_array_equal(raw, props[name])
    r = load_restart(path)
    ex = r["state"].extras
    assert isinstance(ex, Extras)
    assert list(ex) == ["alpha", "count", "flag"]
    for name in ex:
        assert type(ex[name]) is np.ndarray
        assert ex[name].dtype == props[name].dtype, name
        np.testing.assert_array_equal(ex[name], props[name])
    assert r["wet_streak"].dtype == np.int32
    np.testing.assert_array_equal(r["wet_streak"], wet)
    assert "wet_streak" not in ex
    # a loaded state writes the same restart again
    again = _path(tmp_path, backend, "again")
    _write(backend, again, [(r["state"], 5)], wet_streak=r["wet_streak"])
    assert _layout(backend, again)[1] == words
    for name in ("alpha", "count", "flag"):
        np.testing.assert_array_equal(_raw(backend, again, f"restart_extra_{name}"),
                                      props[name])


@pytest.mark.parametrize("backend", EMBEDDED)
def test_rewrite_drops_stale_extra(tmp_path, backend):
    """A later checkpoint without a property leaves its variable in the store
    but drops it from ``restart_optional``, so ``load_restart`` does not
    return it (the listed-words rule).  Faulty loader that turns this red:
    every ``restart_extra_*`` variable read, listed or not."""
    n = 4
    one = _full_state(n).replace(extras=_alpha(n))
    two = _full_state(n)
    p1 = _path(tmp_path, backend, "one")
    _write(backend, p1, [(one, 1)])
    assert list(load_restart(p1)["state"].extras) == ["alpha"]
    p2 = _path(tmp_path, backend, "two")
    _write(backend, p2, [(one, 1), (two, 2)])
    names, words, _ = _layout(backend, p2)
    assert "restart_extra_alpha" in names
    assert not any(w.startswith("restart_extra_") for w in words)
    r = load_restart(p2)
    assert r["step_i"] == 2
    assert r["state"].extras == {}


# ---------------------------------------------------------------------------
# refusals
# ---------------------------------------------------------------------------

def _bypass(state, extras):
    """A state whose ``extras`` skipped the constructor's length check (only
    reachable by assigning after construction)."""
    bad = state.replace()
    object.__setattr__(bad, "extras", Extras(extras))
    return bad


@pytest.mark.parametrize("backend", BACKENDS)
def test_length_refused_before_write(tmp_path, backend):
    """A property of the wrong length is refused with a message naming it,
    and the previous checkpoint (embedded) or file (standalone) still loads
    unchanged.  Faulty implementations that turn this red: no ``extras`` loop
    in ``_check_checkpoint`` (the embedded write fails later without the name,
    or succeeds); ``write_restart_file`` creating the variable directly
    instead of through its length-checked ``_put`` (the netCDF error does
    not name the property)."""
    n = 4
    good = _full_state(n).replace(extras=_alpha(n))
    bad = _bypass(good, {"alpha": np.zeros(n + 1, "f4")})
    path = _path(tmp_path, backend)
    if backend == "standalone":
        write_restart_file(path, good, 1, 101)
        with pytest.raises(ValueError, match="alpha"):
            write_restart_file(path, bad, 2, 102)
    else:
        with TrajectoryWriter(path, n) as w:
            w.write_checkpoint(good, 1, 101)
            with pytest.raises(ValueError, match="alpha"):
                w.write_checkpoint(bad, 2, 102)
    r = load_restart(path)
    assert r["step_i"] == 1
    np.testing.assert_array_equal(r["state"].extras["alpha"], good.extras["alpha"])
    assert r["state"].extras["alpha"].dtype == np.float32


@pytest.mark.parametrize("backend", EMBEDDED)
def test_dtype_change_refused(tmp_path, backend):
    """An embedded checkpoint that finds ``restart_extra_<name>`` with
    another dtype refuses, naming the property and both dtypes, and the
    previous checkpoint stays valid.  Faulty writer that turns this red: no
    dtype check (the second write casts silently)."""
    n = 4
    one = _full_state(n).replace(extras=_alpha(n, "float32"))
    two = _full_state(n).replace(extras=_alpha(n, "float64"))
    path = _path(tmp_path, backend)
    with TrajectoryWriter(path, n) as w:
        w.write_checkpoint(one, 1, 101)
        with pytest.raises(ValueError, match="alpha") as err:
            w.write_checkpoint(two, 2, 102)
    assert "float32" in str(err.value) and "float64" in str(err.value)
    r = load_restart(path)
    assert r["step_i"] == 1
    assert r["state"].extras["alpha"].dtype == np.float32
    np.testing.assert_array_equal(r["state"].extras["alpha"], one.extras["alpha"])



@pytest.mark.parametrize("backend", EMBEDDED)
def test_rewrite_keeps_listed_only(tmp_path, backend):
    """A later checkpoint that drops one property, updates another and adds
    a third: the store keeps the dropped variable, ``restart_optional`` lists
    the other two in name order, and ``load_restart`` returns exactly those
    two with the later values.  Faulty loader that turns this red: every
    ``restart_extra_*`` variable read once any is listed."""
    n = 4
    a = np.linspace(0.5, 2.0, n)
    one = _full_state(n).replace(extras=Extras({
        "alpha": a.astype("f4"), "beta": np.arange(n, dtype="i4")}))
    two = _full_state(n).replace(extras=Extras({
        "beta": np.arange(n, dtype="i4") + 10, "gamma": (a * 3).astype("f8")}))
    path = _path(tmp_path, backend)
    _write(backend, path, [(one, 1), (two, 2)])
    names, words, _ = _layout(backend, path)
    assert "restart_extra_alpha" in names
    assert [w for w in words if w.startswith("restart_extra_")] == [
        "restart_extra_beta", "restart_extra_gamma"]
    ex = load_restart(path)["state"].extras
    assert list(ex) == ["beta", "gamma"]
    np.testing.assert_array_equal(ex["beta"], two.extras["beta"])
    np.testing.assert_array_equal(ex["gamma"], two.extras["gamma"])


@pytest.mark.parametrize("backend", BACKENDS)
def test_unsupported_dtype_refused_before_write(tmp_path, backend):
    """A property whose dtype is not one of ``PROPERTY_DTYPES`` (only
    reachable by assigning ``extras`` after construction) is refused with a
    message naming it, before the previous checkpoint or file is touched, on
    every backend alike.  Faulty writer that turns this red: no dtype-kind
    check (NetCDF fails mid-write and leaves no valid checkpoint; Zarr
    writes the property)."""
    n = 4
    good = _full_state(n).replace(extras=_alpha(n))
    bad = _bypass(good, {"alpha": good.extras["alpha"],
                         "flag": np.zeros(n, dtype=bool)})
    path = _path(tmp_path, backend)
    if backend == "standalone":
        write_restart_file(path, good, 1, 101)
        with pytest.raises(ValueError, match="flag"):
            write_restart_file(path, bad, 2, 102)
    else:
        with TrajectoryWriter(path, n) as w:
            w.write_checkpoint(good, 1, 101)
            with pytest.raises(ValueError, match="flag"):
                w.write_checkpoint(bad, 2, 102)
    r = load_restart(path)
    assert r["step_i"] == 1
    assert list(r["state"].extras) == ["alpha"]

# ---------------------------------------------------------------------------
# NetCDF fill values
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", NETCDF)
def test_fill_value_roundtrip(tmp_path, backend):
    """Every ``restart_extra_*`` variable is created without pre-filling
    (``fill_value=False``), so a property value equal to the netCDF default
    fill of its dtype comes back from ``load_restart`` as a plain array
    equal to the input, and a default ``netCDF4`` read of a byte property
    (``u1``, ``i1``) is not masked.  (For the other dtypes netCDF4 masks the
    default fill value on a default read whatever the file says; a reader
    of those uses ``set_auto_mask(False)``, as ``load_restart`` does.)
    Control variables created with the default fill in the same file ARE
    masked, so this netCDF4 version shows masking where it applies.  Faulty
    writer that turns this red: ``restart_extra_*`` created without
    ``fill_value=False`` (pre-filling on for every dtype, the byte values
    masked)."""
    import netCDF4
    fills = netCDF4.default_fillvals
    n = 3
    props = {"p_i4": np.array([fills["i4"], 1, fills["i4"]], np.int32),
             "p_f8": np.array([fills["f8"], -0.5, 2.0], np.float64),
             "p_u1": np.array([fills["u1"], 0, 3], np.uint8),
             "p_i1": np.array([fills["i1"], 5, -1], np.int8)}
    st = make_state(np.linspace(5.0, 5.2, n), np.full(n, 5.0)).replace(extras=props)
    path = _path(tmp_path, backend)
    _write(backend, path, [(st, 1)])
    r = load_restart(path)
    for name, want in props.items():
        got = r["state"].extras[name]
        assert type(got) is np.ndarray and got.dtype == want.dtype, name
        np.testing.assert_array_equal(got, want)
    with netCDF4.Dataset(path, "a") as ds:
        for dt, name in (("i4", "p_i4"), ("u1", "p_u1")):
            ds.createVariable(f"control_{dt}", dt, ("trajectory",))[:] = props[name]
    with netCDF4.Dataset(path) as ds:
        assert np.ma.is_masked(ds.variables["control_i4"][:])
        assert np.ma.is_masked(ds.variables["control_u1"][:])
        assert ds.variables["control_i4"].get_fill_value() == fills["i4"]
        for name, want in props.items():
            var = ds.variables[f"restart_extra_{name}"]
            assert var.get_fill_value() is None, name          # no pre-filling
            assert var.ncattrs() == [], name                   # no attribute
            raw = var[:]
            np.testing.assert_array_equal(np.ma.getdata(raw), want)
            if want.dtype.itemsize == 1:
                assert not np.ma.is_masked(raw), name


# ---------------------------------------------------------------------------
# 1.3.0 restarts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["standalone_beach.nc", "embedded_beach.nc"])
def test_old_restart_loads(name):
    """A restart written by 1.3.0 loads with no properties in the state and
    its streak under ``"wet_streak"``.  Faulty loader that turns this red:
    ``restart_wet_streak`` attached to the loaded state's ``extras``."""
    exp = json.loads((RESTART_DIR / "expected.json").read_text())[name]
    r = load_restart(str(RESTART_DIR / name))
    assert isinstance(r["state"].extras, Extras)
    assert r["state"].extras == {}
    assert r["wet_streak"].dtype == np.int32
    assert r["wet_streak"].tolist() == exp["wet_streak"]
    assert int(r["step_i"]) == exp["step_i"]
