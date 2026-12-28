"""Times written as dates (``units: day as %Y%m%d.%f``, ``cdo -a``): refused before any output by
``kelp info`` and ``kelp run`` with one text that names the cure, in the files of the currents and in
those of an auxiliary stream."""
from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from kelp.readers import extract_time_info
from tests import _kh_cases as cases
from tests import _shelf_case as shelf
from tests import _surface_drift_synth as sd
from tests._shelf_case import kelp

UNITS = "day as %Y%m%d.%f"
CURE = "convert the files with 'cdo -r copy in.nc out.nc'"
SAID = f"holds dates written as numbers (units '{UNITS}'), not a time since a date; {CURE}"


def _as_numbers(path, name="time"):
    """The times of ``path`` as ``cdo -a`` writes them: 2010-01-02 12:00 is 20100102.5."""
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    days = ds[name].values.astype("datetime64[D]")
    ymd = [int(str(d).replace("-", "")) for d in days]
    ds[name] = (ds[name].dims, ymd + (ds[name].values - days) / np.timedelta64(1, "D"),
                {"units": UNITS, "calendar": "proleptic_gregorian"})
    ds[name].encoding = {}
    ds.to_netcdf(path)


def _refused(cfg, said, output):
    for command in ("info", "run"):
        done = kelp(command, cfg)
        assert (done.code, done.err.splitlines()[-1:]) == (1, [f"error: {said}"]), (command, done)
    assert not output.exists()


@pytest.mark.parametrize("numerics,data", [
    ({}, {}), ({"temporal_interp": False}, {}), ({"file_dt": 86400.0}, {}),
    ({}, {"time_averaging": None, "time_stamp": "end", "time_window": "calendar_day"})],
    ids=["between_records", "record_by_record", "file_dt", "time_stamp"])
def test_currents(tmp_path, numerics, data):
    files = shelf.build(tmp_path)
    for path in files.data.glob("*.nc"):
        _as_numbers(path)
    cfg = shelf.config(files, tmp_path / "run", [[0.5, 60.2, 5.0]], numerics=numerics, data=data)
    _refused(cfg, f"the time axis of the data {SAID}", tmp_path / "run" / "tracks.nc")


def test_auxiliary_stream(tmp_path):
    files = shelf.build(tmp_path)
    wind = sd.wind_file(tmp_path / "wind.nc", np.arange(9) * 86400.0, 5.0, 0.0,
                        lon=np.arange(-1.0, 4.0), lat=np.arange(58.0, 63.0))
    _as_numbers(wind)
    cfg = shelf.config(files, tmp_path / "run", [[0.5, 60.2, 0.0]], three_d=False,
                       data={"aux_streams": {"atmos": sd.stream(wind, sd.WIND_ROLES)}},
                       modules={"windage": {"stream": "atmos", "wind_factor": 0.03}})
    done = kelp("info", cfg)
    assert done.code == 1
    assert SAID in done.err and "data.aux_streams.atmos" in done.err, done.err


@pytest.mark.parametrize("start_date", [True, False], ids=["start_date", "time_origin"])
def test_a_reader_that_dates_seconds_itself(tmp_path, start_date):
    """Files of seconds that say in ``start_date``, or whose configuration says in
    ``mesh.time_origin``, which date second 0 is."""
    cfg, _, _ = cases.write(tmp_path, "oceananigans", diffusion={"enabled": False, "var_kh": None},
                            mesh={} if start_date else {"time_origin": "2024-01-01T00:00:00"})
    with xr.open_dataset(tmp_path / "a.nc", decode_times=False) as ds:
        ds = ds.load()
    ds["time"] = "time", [20240101.0, 20240102.0], {"units": UNITS}
    ds.attrs.pop("start_date")
    if start_date:
        ds.attrs["start_date"] = "2024-01-01T00:00:00"
    ds.to_netcdf(tmp_path / "a.nc")
    _refused(cfg, f"the time axis of the data {SAID}", tmp_path / "run.nc")


def test_times_since_a_date_go_on(tmp_path):
    cfg = shelf.config(shelf.build(tmp_path), tmp_path / "run", [[0.5, 60.2, 5.0]], n_steps=2)
    assert kelp("run", cfg).code == 0


def test_extract_time_info():
    ds = xr.Dataset(coords={"time": ("time", [20100201.0, 20100202.0], {"units": UNITS})})
    with pytest.raises(ValueError, match="dates written as numbers"):
        extract_time_info(ds)
