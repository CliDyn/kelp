"""What a run says about a seed file that is no table of numbers, and about a wind file in
another calendar or without records at the start of the run; each message names the way out,
and the way out works."""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pytest
import xarray as xr

from tests._info_refusal import refusal
from tests import _shelf_case as shelf
from tests import _surface_drift_synth as sd
from tests._shelf_case import kelp


@pytest.fixture(autouse=True)
def _drivers(tmp_path, monkeypatch):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))


@pytest.fixture(scope="module")
def flat(tmp_path_factory):
    return shelf.build(tmp_path_factory.mktemp("flat"))


HEADER = "line 1 holds text where numbers are expected ({!r}): remove the header line or start it " \
         "with #"
COMMAS = "; the columns are separated by blanks, not by commas"


@pytest.mark.parametrize("text, says", [
    ("lon lat depth\n0.5 60.2 5\n", HEADER.format("lon lat depth")),
    ("lon,lat,depth\n0.5,60.2,5\n", HEADER.format("lon,lat,depth") + COMMAS),
    ("# made by hand\n0.5,60.2,5\n",
     "line 2 holds text where numbers are expected ('0.5,60.2,5')" + COMMAS),
    ("0.5 60.2 5\n0.6 60.2 deep\n",
     "line 2 holds text where numbers are expected ('0.6 60.2 deep')"),
    ("0.5 60.2 5\nend of file\n",                       # no header: no advice about one
     "line 2 holds text where numbers are expected ('end of file')"),
    ("0.5 60.2 5\n0.6 60.2\n", "columns"),
])
def test_a_seed_file_that_is_no_table(flat, tmp_path, text, says):
    """The file, the line and what to do, from ``kelp run`` and ``kelp info``.

    Red before: "could not convert string 'lon,lat,depth' to float64 at row 0, column 1"."""
    cfg = shelf.config(flat, tmp_path, [[0.5, 60.2, 5.0]])
    (tmp_path / "seeds.dat").write_text(text)
    with refusal(ValueError) as exc:
        kelp("run", cfg)
    message = str(exc.value)
    assert message.startswith("seed file ") and "seeds.dat" in message
    assert message.endswith(says) if says != "columns" else "number of columns" in message
    info = kelp("info", cfg)
    assert info.code == 1 and info.err.strip().splitlines()[-1] == f"error: {message}"
    (tmp_path / "seeds.dat").write_text("# lon lat depth\n0.5 60.2 5\n")
    assert kelp("run", cfg).code == 0


# ---------------------------------------------------------------------------
# the wind file
# ---------------------------------------------------------------------------

DAY = 86400.0
GRID = dict(lon=np.arange(-2.0, 2.1, 0.5), lat=np.arange(-2.0, 2.1, 0.5))


def _case(tmp, wind, *, calendar, epoch="seconds since 2004-02-26 00:00:00"):
    """Six days at rest from 26 February 2004 in ``calendar`` (hourly steps) and the wind file."""
    mesh = sd.fesom2_mesh(tmp, lon0=-1.0, lat0=-1.0, nx=9, ny=9, step=0.25)
    flow = sd.fesom2_flow(tmp / "uv.nc", mesh, np.arange(7) * DAY, 0.0, 0.0, None)
    with xr.open_dataset(flow, decode_times=False) as ds:
        ds = ds.load()
    ds["time"].attrs.update(units=epoch, calendar=calendar)
    ds.to_netcdf(flow)
    return sd.config(tmp, mesh, flow, n_steps=144, dt=3600.0, seeds=[(0.0, 0.0)],
                     modules={"windage": {"stream": "atmos", "wind_factor": 0.01}},
                     streams={"atmos": sd.stream(wind, {"u10": "u10", "v10": "v10"})})


def _wind(path, hours, *, calendar="standard", first=0.0,
          epoch="seconds since 2004-02-26 00:00:00"):
    """Three-hourly wind that grows by 1 m/s a day."""
    times = first + np.arange(0, hours + 1, 3) * 3600.0
    sd.wind_file(path, times, lambda t, lon, lat: t / DAY + 0.0 * lon, 0.0, **GRID)
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
    ds["time"].attrs.update(units=epoch, calendar=calendar)
    ds.to_netcdf(path)
    return path


def _run(cfg):
    from kelp.cli.main import main
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main(["run", str(cfg)]) == 0


def test_a_wind_file_in_another_calendar(tmp_path):
    """A no-leap ocean with a standard wind over 29 February: refused with the call that converts
    the file, and that call gives a file the run takes."""
    wind = _wind(tmp_path / "wind.nc", 8 * 24)
    cfg = _case(tmp_path, wind, calendar="noleap")
    with refusal(ValueError) as exc:
        kelp("run", cfg)
    assert "calendar standard and the run's calendar noleap are of different classes" in str(
        exc.value)
    assert "with xarray, ds.convert_calendar('noleap') (docs/aux_streams.md §4)" in str(exc.value)
    with xr.open_dataset(wind) as ds:
        ds.convert_calendar("noleap").to_netcdf(tmp_path / "wind_noleap.nc")
    cfg.write_text(cfg.read_text().replace("wind.nc", "wind_noleap.nc"))
    _run(cfg)
    with xr.open_dataset(tmp_path / "out.nc") as ds:
        lon = float(ds["lon"][0, -1])
    # the wind of 26-28 February, then from the value of 1 March on (29 February is left out);
    # the last record of 28 February is 21 h, so the blend to 1 March climbs by 1.125 m/s
    speed = np.interp(np.arange(0, 6 * 24 * 3600 + 1, 60.0),
                      np.r_[np.arange(0, 72, 3), np.arange(72, 145, 3)] * 3600.0,
                      np.r_[np.arange(0, 72, 3) / 24.0, np.arange(96, 169, 3) / 24.0])
    metres = 0.01 * np.sum(0.5 * (speed[1:] + speed[:-1])) * 60.0
    assert lon == pytest.approx(metres / sd.M, rel=1e-4)


def test_360_days_need_align_on():
    from kelp.engine.streams import _convert_arguments
    assert _convert_arguments("standard", "360_day") == "'360_day', align_on='date'"
    assert _convert_arguments("360_day", "noleap") == "'noleap', align_on='date'"
    assert _convert_arguments("noleap", "standard") == "'standard'"


def test_a_stream_that_starts_later(tmp_path):
    """The first possible start date in the message is one the run accepts."""
    wind = _wind(tmp_path / "wind.nc", 4 * 24, first=1.5 * DAY)
    cfg = _case(tmp_path, wind, calendar="standard")
    with refusal(ValueError) as exc:
        kelp("run", cfg)
    assert ("a run starts at 2004-02-27T12:00:00 at the earliest and ends at 2004-03-02T12:00:00 "
            "at the latest (time.start_date, time.duration_days)") in str(exc.value)
    import yaml
    doc = yaml.safe_load(cfg.read_text())
    doc["time"] = {"start_date": "2004-02-27T12:00:00", "duration_days": 4}
    cfg.write_text(yaml.safe_dump(doc))
    _run(cfg)
