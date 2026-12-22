"""The files of the one-column case (``tests/_column_mesh.py``): scalars per record and per depth."""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from kelp.numerics.sampling import sample_field
from kelp.readers import get_reader
from tests._column_mesh import SEED_LAT, SEED_LON, column_files

LEVELS = [0.0, 5.0, 15.0, 30.0, 60.0, 100.0]
MIDS = np.array([2.5, 10.0, 22.5, 45.0, 80.0])
MODE = SimpleNamespace(Fdrift3D=True, max_levels=None)


def _open(mesh_path, data_path):
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(SimpleNamespace(type="fesom2", meshpath=str(mesh_path)))
    return reader, mesh, xr.open_dataset(data_path, decode_times=False)


def _at(reader, mesh, ds, name, record, z):
    """The variable at the seed position and depth ``z``, as a run samples it."""
    field = reader.read_scalar_fields(ds, record, mesh, [name], MODE)[name]
    return float(sample_field(field, mesh, np.array([SEED_LON]), np.array([SEED_LAT]),
                              zs=np.array([z]), method="barycentric")[0])


def test_record_values_read_back(tmp_path):
    """One value per record, the same at every depth and node; a NaN record is NaN everywhere."""
    paths = column_files(tmp_path, LEVELS, scalars={
        "temp": ([25.0] * 4, "degC"), "DiaC": ([1.0, 2.0, np.nan, 4.0], "mmol m-3")})
    reader, mesh, ds = _open(*paths)
    with ds:
        assert ds["temp"].dims == ds["DiaC"].dims == ("time", "nz1", "nod2")
        assert ds["temp"].attrs["units"] == "degC"
        assert ds["DiaC"].attrs["units"] == "mmol m-3"
        node = reader.read_scalar_fields(ds, 1, mesh, ["temp"], MODE)["temp"]
        assert node.shape == (5, mesh.n_nodes) and np.all(node == 25.0)
        for z in (0.0, 7.0, 99.0):
            assert _at(reader, mesh, ds, "temp", 3, z) == pytest.approx(25.0, rel=1e-14)
            assert _at(reader, mesh, ds, "DiaC", 1, z) == pytest.approx(2.0, rel=1e-14)
            assert np.isnan(_at(reader, mesh, ds, "DiaC", 2, z))
            assert _at(reader, mesh, ds, "DiaC", 3, z) == pytest.approx(4.0, rel=1e-14)
        assert np.all(np.isnan(ds["DiaC"].values[2]))


def test_profile_of_the_layer_mids(tmp_path):
    """A callable gets the layer-mid depths; its profile is the same at every record and node."""
    seen = []

    def theta(mid):
        seen.append(np.array(mid))
        return 20.0 - 0.1 * mid

    paths = column_files(tmp_path, LEVELS, scalars={"temp": (theta, "degC"),
                                                    "salt": (lambda mid: 35.0 + 0.0 * mid, None)})
    np.testing.assert_array_equal(seen[0], MIDS)
    reader, mesh, ds = _open(*paths)
    with ds:
        expected = np.broadcast_to((20.0 - 0.1 * MIDS)[None, :, None], ds["temp"].shape)
        np.testing.assert_array_equal(ds["temp"].values, expected)
        assert "units" not in ds["salt"].attrs
        assert _at(reader, mesh, ds, "temp", 0, 22.5) == pytest.approx(17.75, rel=1e-14)


def test_scalars_without_depth(tmp_path):
    """``scalars_2d`` writes ``(time, nod2)``: one value per record, no vertical dimension."""
    paths = column_files(tmp_path, LEVELS, scalars_2d={
        "NPPd": ([0.8, np.nan, 0.6, 0.5], "mmol m-2 d-1"), "MLD": ([10.0] * 4, None)})
    reader, mesh, ds = _open(*paths)
    with ds:
        assert ds["NPPd"].dims == ("time", "nod2")
        assert ds["NPPd"].attrs["units"] == "mmol m-2 d-1"
        assert "units" not in ds["MLD"].attrs
        np.testing.assert_array_equal(ds["NPPd"].values[:, 0], [0.8, np.nan, 0.6, 0.5])
        field = reader.read_scalar_fields(ds, 2, mesh, ["NPPd"], MODE)["NPPd"]
        assert field.shape == (mesh.n_nodes,) and np.all(field == 0.6)


@pytest.mark.parametrize("key", ["scalars", "scalars_2d"])
@pytest.mark.parametrize("values", [[25.0] * 3, [25.0], 25.0])
def test_one_value_per_record_is_required(tmp_path, key, values):
    """A series of another length than the records is an error, never broadcast."""
    with pytest.raises(ValueError, match=r"temp: .* one value per record \(4\)"):
        column_files(tmp_path, LEVELS, **{key: {"temp": (values, "degC")}})


def test_record_spacing(tmp_path):
    """``record_dt`` spaces the records, from 2000-01-01 or from ``t0``; without it, one hour."""
    day = 86400.0
    for name, kwargs, units, step in (
            ("default_epoch", {"record_dt": 130 * day}, "seconds since 2000-01-01 00:00:00", 130 * day),
            ("t0", {"record_dt": 5 * day, "t0": "2010-03-01 00:00:00", "calendar": "noleap"},
             "seconds since 2010-03-01 00:00:00", 5 * day),
            ("numeric", {"record_dt": 60.0, "time_units": "seconds"}, "seconds", 60.0),
            ("hourly", {"t0": "2010-03-01 00:00:00"}, "seconds since 2010-03-01 00:00:00", 3600.0)):
        _, data_path = column_files(tmp_path / name, LEVELS, n_time=3, **kwargs)
        with xr.open_dataset(data_path, decode_times=False) as ds:
            np.testing.assert_array_equal(ds["time"].values, [0.0, step, 2 * step])
            assert ds["time"].attrs["units"] == units
            if name != "numeric":
                assert ds["time"].attrs["calendar"] == kwargs.get("calendar", "proleptic_gregorian")


def test_first_interface_below_the_surface(tmp_path):
    """Interfaces from 5 m: the mesh table starts at 5 and the layers are read at their depths."""
    levels = [5.0, 10.0, 20.0, 35.0, 65.0, 105.0]
    paths = column_files(tmp_path, levels, scalars={"temp": (lambda mid: mid, "degC")})
    reader, mesh, ds = _open(*paths)
    with ds:
        assert mesh.sigma[0] == 5.0
        np.testing.assert_array_equal(mesh.sigma, levels)
        assert np.all(mesh.depth == 105.0)
        assert _at(reader, mesh, ds, "temp", 0, 15.0) == pytest.approx(15.0, rel=1e-14)


def test_defaults_write_only_the_velocity_case(tmp_path):
    """Without the keywords the files hold the velocity case alone, on the hourly axis."""
    parameters = inspect.signature(column_files).parameters
    assert list(parameters)[-3:] == ["scalars", "record_dt", "scalars_2d"]
    assert all(parameters[k].default is None for k in ("scalars", "record_dt", "scalars_2d"))
    _, data_path = column_files(tmp_path, LEVELS)
    with xr.open_dataset(data_path, decode_times=False) as ds:
        assert set(ds.data_vars) == {"unod", "vnod", "w", "ssh"}
        np.testing.assert_array_equal(ds["time"].values, 3600.0 * np.arange(4))
