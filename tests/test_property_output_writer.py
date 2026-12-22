"""Module properties as trajectory output — the writer side.

``TrajectoryWriter.declare_properties`` creates one NaN-filled ``(trajectory,
time)`` variable per float property before the first record, with the
property's own attributes; the record code then writes each property at every
record (the value from ``append(..., sampled=...)``, NaN when a record lacks
it), ``reopen`` finds the variables again, and a store continued after records
were written without a property is refused.  Every store here is synthetic and
written in ``tmp_path``; each test runs on NetCDF (streaming and buffered) and
Zarr unless it names one backend.
"""
from __future__ import annotations

import netCDF4 as nc4
import numpy as np
import pytest

zarr = pytest.importorskip("zarr")

from kelp import writers as W  # noqa: E402
from kelp.core.particles import make_state  # noqa: E402
from kelp.core.properties import PropertySpec  # noqa: E402
from kelp.writers import TrajectoryWriter, load_trajectories  # noqa: E402

P = 4
RUN = '{"run": {"property": 1}}'

SPEC_FULL = PropertySpec("w_drop", "float64", initial=0.0, units="m s-1",
                         standard_name="upward_sea_water_velocity",
                         long_name="settling velocity")
SPEC_BARE = PropertySpec("load", "float32", initial=0.0)

ATTRS_FULL = {"units": "m s-1", "standard_name": "upward_sea_water_velocity",
              "long_name": "settling velocity",
              "comment": "per-particle module property",
              "coordinates": "lat lon z"}
ATTRS_BARE = {"comment": "per-particle module property",
              "coordinates": "lat lon z"}


@pytest.fixture(params=["nc", "nc-buffered", "zarr"])
def backend(request):
    """(file suffix, flush_every)."""
    return {"nc": (".nc", 0), "nc-buffered": (".nc", 2),
            "zarr": (".zarr", 0)}[request.param]


def _path(tmp_path, backend, stem="out"):
    return str(tmp_path / (stem + backend[0]))


def _writer(path, backend, *, float32=False, meta=None):
    return TrajectoryWriter(path, P, metadata=meta, flush_every=backend[1],
                            float32=float32)


def _state(k):
    st = make_state(5.0 + 0.01 * k + 0.001 * np.arange(P),
                    50.0 + 0.002 * np.arange(P), 10.0 + k + np.arange(P))
    lon = st.lon.copy()
    lon[(k + np.arange(P)) % 3 == 0] = np.nan
    return st.replace(lon=lon)


def _values(k, dtype=np.float64):
    """Property values of record ``k``: exact in float32, one NaN."""
    v = (np.arange(P, dtype=np.float64) + 0.25 * k - 1.0).astype(dtype)
    v = v.astype(np.float64)
    v[k % P] = np.nan
    return v


def _var_info(path, name):
    """(dims, record count, dtype, fill value, attributes in order) of one
    variable of the store, read through a second handle; ``None`` when the
    store has no such variable."""
    if path.endswith(".zarr"):
        g = zarr.open_group(path, mode="r")
        if name not in g:
            return None
        a = g[name]
        return (tuple(a.metadata.dimension_names), int(a.shape[1]),
                np.dtype(a.dtype), a.fill_value, dict(a.attrs))
    with nc4.Dataset(path, "r") as ds:
        if name not in ds.variables:
            return None
        v = ds.variables[name]
        attrs = {k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"}
        fill = v.getncattr("_FillValue") if "_FillValue" in v.ncattrs() else None
        return (tuple(v.dimensions), int(v.shape[1]), np.dtype(v.dtype), fill,
                attrs)


def _var_names(path):
    if path.endswith(".zarr"):
        return sorted(zarr.open_group(path, mode="r").array_keys())
    with nc4.Dataset(path, "r") as ds:
        return sorted(ds.variables)


def _n_records(path):
    return int(load_trajectories(path)["time"].shape[0])


def _assert_attrs(got, want):
    assert list(got) == list(want)
    for k, v in want.items():
        assert got[k] == v, k


# ---------------------------------------------------------------------------
# 1. declared before the first record, written at every record
# ---------------------------------------------------------------------------

def test_declared_before_the_first_record(tmp_path, backend):
    """Both variables exist after ``declare_properties`` and before any
    ``append``: dims ``(trajectory, time)``, zero records, the record dtype,
    NaN fill, exactly the property attributes (``units``, ``standard_name``,
    ``long_name`` only when set).  Records carry the values; a record
    without them reads NaN.  Red when the variable is left to the first
    record's lazy sampled-field creation (no variable yet; the sampled
    comment), or when it takes the sampled-field attributes."""
    path = _path(tmp_path, backend)
    w = _writer(path, backend).open()
    w.declare_properties([SPEC_FULL, SPEC_BARE])
    for spec, attrs in ((SPEC_FULL, ATTRS_FULL), (SPEC_BARE, ATTRS_BARE)):
        info = _var_info(path, spec.name)
        assert info is not None, f"{spec.name} not declared before a record"
        dims, n, dtype, fill, got = info
        assert dims == ("trajectory", "time")
        assert n == 0
        assert dtype == np.float64
        assert np.isnan(fill)
        _assert_attrs(got, attrs)
    assert W._property_attrs(SPEC_FULL) == ATTRS_FULL
    assert W._property_attrs(SPEC_BARE) == ATTRS_BARE

    for k in range(3):
        w.append(_state(k), float(k),
                 sampled={"w_drop": _values(k), "load": _values(k + 1)})
    w.append(_state(3), 3.0)
    w.close()

    d = load_trajectories(path)
    assert d["w_drop"].shape == (P, 4) and d["load"].shape == (P, 4)
    for k in range(3):
        np.testing.assert_array_equal(d["w_drop"][:, k], _values(k))
        np.testing.assert_array_equal(d["load"][:, k], _values(k + 1))
    assert np.isnan(d["w_drop"][:, 3]).all()
    assert np.isnan(d["load"][:, 3]).all()
    # the attributes are still the property's after the records
    _assert_attrs(_var_info(path, "w_drop")[4], ATTRS_FULL)
    _assert_attrs(_var_info(path, "load")[4], ATTRS_BARE)


# ---------------------------------------------------------------------------
# 2. float32 records
# ---------------------------------------------------------------------------

def test_float32_records(tmp_path, backend):
    """Under ``float32=True`` the variables are float32 and every value is
    ``numpy.float32`` of the float64 value, NaN kept; a float32 property in a
    float64 store is exact.  Red when the variable is created float64
    regardless of the writer's precision."""
    vals = [np.array([0.1, -1.0 / 3.0, np.nan, 2.0e-7]) + k for k in range(3)]

    path = _path(tmp_path, backend, "f4")
    w = _writer(path, backend, float32=True).open()
    w.declare_properties([SPEC_FULL, SPEC_BARE])
    assert _var_info(path, "w_drop")[2] == np.float32
    assert _var_info(path, "load")[2] == np.float32
    for k in range(3):
        w.append(_state(k), float(k), sampled={"w_drop": vals[k]})
    w.close()
    d = load_trajectories(path)
    assert d["w_drop"].dtype == np.float32
    assert d["load"].dtype == np.float32
    for k in range(3):
        want = vals[k].astype(np.float32)
        np.testing.assert_array_equal(d["w_drop"][:, k].view(np.uint32),
                                      want.view(np.uint32))
    assert np.isnan(d["load"]).all()

    # a float32 property in a float64 store: its values pass exactly
    path64 = _path(tmp_path, backend, "f8")
    w = _writer(path64, backend).open()
    w.declare_properties([SPEC_BARE])
    v32 = [vals[k].astype(np.float32) for k in range(3)]
    for k in range(3):
        w.append(_state(k), float(k),
                 sampled={"load": np.asarray(v32[k], dtype=np.float64)})
    w.close()
    d = load_trajectories(path64)
    assert d["load"].dtype == np.float64
    for k in range(3):
        np.testing.assert_array_equal(
            d["load"][:, k].view(np.uint64),
            np.asarray(v32[k], dtype=np.float64).view(np.uint64))


# ---------------------------------------------------------------------------
# 3. reopen finds the variable
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("float32", [False, True])
def test_reopen_finds_the_variable(tmp_path, backend, float32):
    """A resumed store with a declared property, 4 records, reopened at 2:
    ``declare_properties`` again creates nothing (the variable set is
    unchanged, the attributes and dtype kept through the truncation), the
    next record lands in record 2 and records 0-1 are unchanged.  Red when
    ``reopen`` leaves the property out of the sampled-field list."""
    path = _path(tmp_path, backend)
    meta = {"kelp_run_record": RUN}
    w = _writer(path, backend, float32=float32, meta=meta).open()
    w.declare_properties([SPEC_FULL])
    for k in range(4):
        w.append(_state(k), float(k), sampled={"w_drop": _values(k)})
    w.close()
    before = load_trajectories(path)
    names = _var_names(path)

    w = _writer(path, backend, float32=float32, meta=meta)
    w.reopen(2, run_record=RUN, last_time=1.0)
    w.declare_properties([SPEC_FULL])
    w.append(_state(7), 2.0, sampled={"w_drop": _values(7)})
    w.close()

    assert _var_names(path) == names
    dims, n, dtype, fill, attrs = _var_info(path, "w_drop")
    assert n == 3
    assert dtype == (np.float32 if float32 else np.float64)
    assert np.isnan(fill)
    _assert_attrs(attrs, ATTRS_FULL)
    d = load_trajectories(path)
    np.testing.assert_array_equal(d["w_drop"][:, :2], before["w_drop"][:, :2])
    want = _values(7).astype(np.float32) if float32 else _values(7)
    np.testing.assert_array_equal(d["w_drop"][:, 2], want)


# ---------------------------------------------------------------------------
# 4. a store without the variable is refused once it holds records
# ---------------------------------------------------------------------------

def test_reopen_without_the_variable_refused(tmp_path, backend):
    """A store written without the property, reopened at 2 records:
    ``declare_properties`` refuses naming the property and the path and
    creates nothing.  Reopened at 0 records, the variable is created.  Red
    when the refusal is dropped (the variable created with records 0-1 NaN)
    or also raised at 0 records."""
    path = _path(tmp_path, backend)
    meta = {"kelp_run_record": RUN}
    w = _writer(path, backend, meta=meta).open()
    for k in range(4):
        w.append(_state(k), float(k))
    w.close()
    names = _var_names(path)

    w = _writer(path, backend, meta=meta)
    w.reopen(2, run_record=RUN, last_time=1.0)
    with pytest.raises(ValueError) as e:
        w.declare_properties([SPEC_FULL])
    msg = str(e.value)
    assert msg == (
        f"cannot continue {path}: the store holds 2 records and no variable "
        "'w_drop'; it was written by a run that did not write this property "
        "(another version of KELP, or the property not written); valid: "
        "start the run again in a new output folder")
    w.close()
    assert _var_names(path) == names
    assert _n_records(path) == 2

    w = _writer(path, backend, meta=meta)
    w.reopen(0, run_record=RUN, last_time=None)
    w.declare_properties([SPEC_FULL])
    w.close()
    assert _var_names(path) == sorted(names + ["w_drop"])
    info = _var_info(path, "w_drop")
    assert info[1] == 0
    _assert_attrs(info[4], ATTRS_FULL)


def test_reopen_with_the_property_names_refuses_before_truncating(tmp_path, backend):
    """A store of 4 records written without the property, reopened at 2 records with
    ``properties=["w_drop"]``: ``reopen`` itself refuses with the message of
    ``declare_properties`` (the 4 records the store holds) and the store keeps its 4
    records and its variables; reopened at 0 records with the same names, nothing is
    refused.  Red when ``reopen`` ignores ``properties`` (no error; the store truncated
    to 2 records) or refuses also at 0 records."""
    path = _path(tmp_path, backend)
    meta = {"kelp_run_record": RUN}
    w = _writer(path, backend, meta=meta).open()
    for k in range(4):
        w.append(_state(k), float(k))
    w.close()
    names = _var_names(path)

    w = _writer(path, backend, meta=meta)
    with pytest.raises(ValueError) as e:
        w.reopen(2, run_record=RUN, last_time=1.0, properties=["w_drop"])
    assert _n_records(path) == 4
    assert _var_names(path) == names
    assert str(e.value) == (
        f"cannot continue {path}: the store holds 4 records and no variable "
        "'w_drop'; it was written by a run that did not write this property "
        "(another version of KELP, or the property not written); valid: "
        "start the run again in a new output folder")

    w = _writer(path, backend, meta=meta)
    w.reopen(0, run_record=RUN, last_time=None, properties=["w_drop"])
    w.declare_properties([SPEC_FULL])
    w.close()
    assert _var_names(path) == sorted(names + ["w_drop"])
    assert _var_info(path, "w_drop")[1] == 0


# ---------------------------------------------------------------------------
# 5. refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad, exc, text", [
    (PropertySpec("n_hits", "int32", initial=0), ValueError,
     "declare_properties: property 'n_hits' has the dtype int32; only float64 "
     "and float32 properties are written to the trajectory output"),
    (PropertySpec("vel_u", "float64"), ValueError,
     "'vel_u' is reserved in trajectory output"),
    (PropertySpec("restart_x", "float64"), ValueError,
     "'restart_x' is reserved in trajectory output"),
    ("w_drop", TypeError, "PropertySpec"),
], ids=["int32", "vel_u", "restart_x", "not_a_spec"])
def test_declare_properties_refusals(tmp_path, backend, bad, exc, text):
    """A spec the trajectory output cannot hold is refused before any
    variable is created (a valid spec before it in the list included); a
    writer that is not open raises ``RuntimeError``; a fresh writer that
    already holds a record is refused as a store without the variable.  Red
    when the dtype check is dropped (an integer variable created)."""
    path = _path(tmp_path, backend)
    w = _writer(path, backend).open()
    names = _var_names(path)
    with pytest.raises(exc) as e:
        w.declare_properties([SPEC_BARE, bad])
    assert text in str(e.value)
    assert _var_names(path) == names
    w.close()
    assert _var_names(path) == names

    # not open: never opened, and closed
    with pytest.raises(RuntimeError, match="not open"):
        _writer(_path(tmp_path, backend, "never"), backend).declare_properties(
            [SPEC_BARE])
    with pytest.raises(RuntimeError, match="not open"):
        w.declare_properties([SPEC_BARE])

    # a fresh writer after one record
    path2 = _path(tmp_path, backend, "late")
    w = _writer(path2, backend).open()
    w.append(_state(0), 0.0)
    with pytest.raises(ValueError, match=r"the store holds 1 records and no "
                                         r"variable 'load'"):
        w.declare_properties([SPEC_BARE])
    w.close()
    assert "load" not in _var_names(path2)


# ---------------------------------------------------------------------------
# 6. Zarr: zero records and padding
# ---------------------------------------------------------------------------

def test_zarr_padding_and_zero_records(tmp_path, monkeypatch):
    """Zarr: a store declared and closed with 0 records holds the variable
    with shape ``(P, 0)``; with 5 records over two obs chunks (records with
    and without values) its shape is ``(P, 5)``, as ``lon``'s.  Red when the
    name is not enrolled among the written record variables (no column
    written)."""
    monkeypatch.setattr(W._ZarrBackend, "TARGET_CHUNK_BYTES", 4 * P * 8)
    backend = (".zarr", 0)

    p0 = _path(tmp_path, backend, "zero")
    w = _writer(p0, backend).open()
    w.declare_properties([SPEC_FULL])
    w.close()
    g = zarr.open_group(p0, mode="r")
    assert g["w_drop"].shape == (P, 0)
    assert g["lon"].shape == (P, 0)

    p5 = _path(tmp_path, backend, "five")
    w = _writer(p5, backend).open()
    w.declare_properties([SPEC_FULL])
    for k in range(5):
        w.append(_state(k), float(k),
                 sampled=None if k in (1, 4) else {"w_drop": _values(k)})
    w.close()
    g = zarr.open_group(p5, mode="r")
    assert g["w_drop"].shape == g["lon"].shape == (P, 5)
    got = np.asarray(g["w_drop"][...])
    for k in range(5):
        if k in (1, 4):
            assert np.isnan(got[:, k]).all()
        else:
            np.testing.assert_array_equal(got[:, k], _values(k))
