"""One record of an auxiliary stream is read from the file that holds it.

Ten years of hourly wind are 87 672 records in twenty files.  A record taken from the variable
concatenated over all files costs a pass over the task graph of all records, seconds instead of
milliseconds; :func:`kelp.readers.streams.stream_record` goes to the file.
"""
from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AuxStreamConfig, AuxVariable
from kelp.readers.cf_latlon import CfLatLonReader
from kelp.readers.streams import stream_record

COUNTS = (3, 1, 4)


@pytest.fixture
def stream(tmp_path):
    """Two variables, each in three files of 3, 1 and 4 hourly records; latitude descends."""
    lat, lon = np.array([10.0, 0.0, -10.0]), np.arange(0.0, 40.0, 10.0)
    rng, first = np.random.default_rng(1), 0
    whole = {"u": [], "v": []}
    for k, n in enumerate(COUNTS):
        for name, records in whole.items():
            data = rng.normal(size=(n, 3, 4))
            records.append(data)
            xr.Dataset({name: (("time", "lat", "lon"), data, {"units": "m s-1"})}, coords={
                "time": ("time", np.arange(first, first + n, dtype=float),
                         {"units": "hours since 2005-01-01"}),
                "lat": ("lat", lat, {"units": "degrees_north"}),
                "lon": ("lon", lon, {"units": "degrees_east"})}).to_netcdf(
                    tmp_path / f"{name}.{k}.nc")
        first += n
    spec = AuxStreamConfig(name="atmos", reader="cf_latlon", path=(str(tmp_path / "*.nc"),),
                           variables=(AuxVariable("u10", ("u",)), AuxVariable("v10", ("v",))),
                           time_averaging="instant")
    ds = CfLatLonReader.open_stream(spec, None, None)
    return ds, CfLatLonReader.stream_grid(ds, spec, None, None), {
        name: np.concatenate(records) for name, records in whole.items()}


def test_every_record_from_its_file(stream):
    """All records of both variables, across the file borders, equal the written ones, and the
    same record of the concatenated variable.  Mutants: ``bisect_left`` -> red (the first record
    of a file); the start of the file not subtracted -> red."""
    ds, grid, whole = stream
    for i in range(sum(COUNTS)):
        got = CfLatLonReader.read_stream_record(ds, i, grid, {"u10": ("u",), "v10": ("v",)},
                                                None, None)
        for role, name in (("u10", "u"), ("v10", "v")):
            np.testing.assert_array_equal(got[role], whole[name][i][::-1])
            np.testing.assert_array_equal(stream_record(ds, name, i).values,
                                          ds[name].isel(time=i).values)


def test_no_task_graph_for_a_record(stream, monkeypatch):
    """A record is read without a task graph.  Mutant: the record taken from the concatenated
    variable -> red."""
    ds, grid, whole = stream
    import dask.threaded

    def refuse(*args, **kwargs):
        raise AssertionError("a record was read through a task graph")
    monkeypatch.setattr(dask.threaded, "get", refuse)
    monkeypatch.setattr(dask.base, "compute", refuse)
    got = CfLatLonReader.read_stream_record(ds, 5, grid, ["u"], None, None)
    np.testing.assert_array_equal(got["u"], whole["u"][5][::-1])


def test_plain_dataset(stream):
    """A dataset that was not combined here is read by the concatenated variable."""
    ds, _, whole = stream
    np.testing.assert_array_equal(stream_record(xr.Dataset({"u": ds["u"]}), "u", 4).values,
                                  whole["u"][4])
