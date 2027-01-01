"""A record missing in the forcing: the run stops before any output, or fills the gap.

A record is missing where two neighbours of an otherwise even series lie more than 1.5 times the
usual interval apart.  Only the records that the run reads count.  ``data.fill_gaps: true`` lets
the run go on, with a straight line in time across the gap.  Only synthetic files.  Each test names
the mutant that turns it red.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
import xarray as xr

from tests import _shelf_case as shelf
from tests import test_aux_streams_cycle as cyc
from tests._shelf_case import kelp
from tests.test_aux_streams_cycle import _drivers, probes  # noqa: F401  (fixtures)

IN = [0.4, 60.2, 5.0]
DAY = 86400.0
#: the run of most cases starts on the second record and reads five
LONG = {"start_time_idx": 1, "n_steps": 96}


def _ocean(folder, missing=(3,)):
    """Eight daily records whose current grows by the same amount from day to day, without the
    records ``missing``: a straight line in time across the gap is the complete series."""
    case = shelf.build(folder)
    for path in case.data.glob("*.nc"):
        with xr.open_dataset(path) as ds:
            ds = ds.load()
        if "unod" in ds:
            ds["unod"] = ds["unod"] * (1.0 + np.arange(ds.sizes["time"]))[:, None, None]
        keep = [k for k in range(ds.sizes["time"]) if k not in missing]
        ds.isel(time=keep).to_netcdf(path, encoding={"time": {"units": "seconds since 2010-01-01"}})
    return case


def _config(folder, case, time=LONG, **data):
    return shelf.config(case, folder, [IN], time={**time},
                        data={"time_averaging": "instant", **data})


def _both(cfg):
    return kelp("info", cfg), kelp("run", cfg)


def _lon(cfg):
    with xr.open_dataset(cfg.parent / "tracks.nc") as ds:
        return ds["lon"].values.copy()


# ---------------------------------------------------------------------------
# the currents of the run
# ---------------------------------------------------------------------------

def test_a_gap_stops_the_run(tmp_path):
    """One line, the same from both commands, and no output file.  Mutant: a warning only."""
    cfg = _config(tmp_path / "r", _ocean(tmp_path / "in"))
    info, ran = _both(cfg)
    assert info.code == ran.code == 1
    assert info.err == ran.err and info.err.count("\n") == 1, (info.err, ran.err)
    for part in ("error: data.ncinput: a record is missing: 2 days lie between the stamps 2010-01-04",
                 "and 2010-01-06", "usually 1;", "valid: complete files", "data.fill_gaps: true"):
        assert part in info.err, info.err
    assert not (cfg.parent / "tracks.nc").exists()


@pytest.mark.parametrize("time_dir, time", [(1, {"start_time_idx": 3, "n_steps": 72}),
                                            (-1, {"start_time_idx": 2, "n_steps": 48})])
def test_a_run_beside_the_gap_goes_without_a_word(tmp_path, time_dir, time):
    """After the gap, and backward from before it.  Mutant: the whole axis checked."""
    cfg = shelf.config(_ocean(tmp_path / "in"), tmp_path / "r", [IN], time=time,
                       mode={"time_dir": time_dir}, data={"time_averaging": "instant"})
    info, ran = _both(cfg)
    assert info.code == ran.code == 0, info.err + ran.err
    assert info.err == "" and not [t for t in ran.warned if "lie between" in t]


def test_a_gap_in_a_later_realization_stops_the_run(tmp_path):
    """The first realization ends before the gap.  Mutant: only the first start looked at."""
    cfg = _config(tmp_path / "r", _ocean(tmp_path / "in"),
                  time={"start_time_idx": 0, "n_steps": 24, "num_runs": 3, "run_interval": 1})
    info, ran = _both(cfg)
    assert info.code == ran.code == 1 and "a record is missing" in info.err


def test_filled_it_is_a_straight_line_in_time(tmp_path):
    """The same tracks as with the complete files, and one warning.  Mutants: no warning; the
    record before the gap held."""
    whole = _config(tmp_path / "whole", _ocean(tmp_path / "all", missing=()))
    filled = _config(tmp_path / "fill", _ocean(tmp_path / "in"), fill_gaps=True)
    info, ran = _both(filled)
    assert info.code == ran.code == kelp("run", whole).code == 0, info.err
    text, = [t for t in ran.warned if "lie between" in t]
    assert text.startswith("data.ncinput: data.fill_gaps: 2 days lie between the stamps 2010-01-04")
    assert "interpolates in time" in text
    assert info.err.splitlines() == [f"warning: {text}"]
    lon = _lon(whole)
    assert np.ptp(lon) > 0.2
    np.testing.assert_allclose(_lon(filled), lon, atol=1e-9)


def test_a_mean_behind_the_gap_needs_its_window(tmp_path):
    """``mean`` takes the window from the stamp before, which is missing: the key alone does not
    help, with the stamp and the window of the files the run goes as on complete files.
    Mutant: the key accepted, the record half a day early."""
    case = _ocean(tmp_path / "in")
    for fill in (False, True):
        cfg = _config(tmp_path / f"m{fill}", case, time_averaging="mean", fill_gaps=fill)
        info, ran = _both(cfg)
        assert info.code == ran.code == 1 and info.err == ran.err
        for part in ("data.time_stamp: end and data.time_window", "data.fill_gaps: true",
                     "in place of data.time_averaging"):
            assert part in info.err, info.err
    clock = {"time_averaging": None, "time_stamp": "end", "time_window": "1 d"}
    whole = _config(tmp_path / "whole", _ocean(tmp_path / "all", missing=()), **clock)
    filled = _config(tmp_path / "fill", case, fill_gaps=True, **clock)
    info, ran = _both(filled)
    assert info.code == ran.code == kelp("run", whole).code == 0, info.err + ran.err
    text, = {t for t in ran.warned if "data.fill_gaps" in t}
    assert "no record covers 2010-01-04T00:00:00 to 2010-01-05T00:00:00; the run interp" in text
    assert text in info.warned
    np.testing.assert_allclose(_lon(filled), _lon(whole), atol=1e-9)
    plain = kelp("info", _config(tmp_path / "plain", case, **clock))
    assert plain.code == 1 and "gap — no record covers" in plain.err
    assert "data.fill_gaps: true" in plain.err


def test_an_even_series_far_apart_is_no_gap(tmp_path):
    """Every second record of a daily series.  Mutant: the interval compared with a day."""
    cfg = _config(tmp_path / "r", _ocean(tmp_path / "in", missing=(1, 3, 5, 7)),
                  time={"start_time_idx": 0, "n_steps": 96})
    info, ran = _both(cfg)
    assert info.code == ran.code == 0 and info.err == ""


def test_a_cycled_run_counts_every_interval(tmp_path):
    """The run wraps before it comes to the gap and then passes it.  Mutant: the records up to
    the end of the axis only."""
    case = _ocean(tmp_path / "in", missing=(3,))
    cfg = _config(tmp_path / "r", case, time={"start_time_idx": 5, "n_steps": 60,
                                              "on_exhausted": "cycle"})
    info, ran = _both(cfg)
    assert info.code == ran.code == 1 and "a record is missing" in info.err


def test_the_key_is_not_in_the_records_of_a_run(tmp_path):
    """A chain begun without the key goes on with it: what a run computes is the same.
    Mutant: the key recorded."""
    from kelp.core.config import load_config
    from kelp.resume import RUN_RECORD_DROP_IF_NONE, RUN_RECORD_SKIP, run_sections
    from kelp.statistics.collection import _COMPAT_SKIP
    case = _ocean(tmp_path / "in")
    kw = dict(temporal_interp=True, composition=None, time_averaging="instant",
              drop_if_none=RUN_RECORD_DROP_IF_NONE)
    configs = [load_config(_config(tmp_path / str(f), case, fill_gaps=f, inicloud="s",
                                   output_path="o")) for f in (False, True)]
    for skip in (RUN_RECORD_SKIP, _COMPAT_SKIP):
        one, two = (run_sections(c, None, skip=skip, **kw)["run"]["data"] for c in configs)
        assert one == two and "fill_gaps" not in one


@pytest.mark.parametrize("value", ["yes please", 1])
def test_another_value_is_refused(value):
    from kelp.core.config import DataConfig
    with pytest.raises(ValueError, match=r"data\.fill_gaps must be true or false, got"):
        DataConfig(fill_gaps=value)


def test_an_unknown_length_is_told(tmp_path):
    """``kelp info`` without a number of steps cannot say what the run reads: a warning.
    Mutant: silent."""
    cfg = _config(tmp_path / "r", _ocean(tmp_path / "in"), time={"start_time_idx": 0,
                                                                "n_steps": None})
    info = kelp("info", cfg)
    assert info.code == 0
    assert "2 days lie between" in info.err and "a run that reads both stops" in info.err


# ---------------------------------------------------------------------------
# the auxiliary streams
# ---------------------------------------------------------------------------

def _wind(path, missing=(4,), **entry):
    """Hourly wind that grows evenly, without the records ``missing``."""
    hours = np.delete(np.arange(25), missing)
    return cyc._wind(path, hours * cyc.H, hours[:, None, None, None] * np.ones((2, 6, 11)), **entry)


def _windy(tmp, wind, *, n_steps=10, start=0, out="out.nc", **data):
    import yaml
    cfg = cyc._config(tmp, cyc._ocean(tmp / "o.nc"), wind, cycle=False, n_steps=n_steps,
                      start=start, out=out)
    doc = yaml.safe_load(cfg.read_text())
    doc["data"].update(data)
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    return cfg


CLOCKS = [{"time_averaging": "instant"}, {"time_stamp": "instant", "time_window": "1 h"}]


@pytest.mark.parametrize("clock", CLOCKS)
def test_a_gap_in_a_stream(tmp_path, clock):
    """Refused, and filled with the key: the tracks of the complete wind.  Mutants: the streams
    left out; the key not handed to the streams."""
    clock = {"time_averaging": None, **clock}
    gap = _wind(tmp_path / "gap.nc", **clock)
    info, ran = _both(_windy(tmp_path, gap))
    assert info.code == ran.code == 1
    assert info.err.startswith("error: data.aux_streams.atmos: ") and info.err == ran.err
    assert "data.fill_gaps: true" in info.err
    _, ran = _both(_windy(tmp_path, gap, out="filled.nc", fill_gaps=True))
    assert ran.code == 0, ran.err
    texts = {t for t in ran.warned if "data.fill_gaps" in t}
    assert all("data.fill_gaps: " + ("2 hours lie between " if "time_averaging" in clock and
               clock["time_averaging"] else "no record covers ") in t for t in texts) and texts
    whole = _wind(tmp_path / "all.nc", missing=(), **clock)
    assert kelp("run", _windy(tmp_path, whole, out="whole.nc")).code == 0
    got, want = (cyc._tracks(tmp_path / f"{n}.nc")["lon"] for n in ("filled", "whole"))
    assert np.ptp(want) > 0
    np.testing.assert_allclose(got, want, atol=1e-9)


def test_a_gap_of_a_stream_that_the_run_does_not_read(tmp_path):
    """The gap lies behind the end of the run.  Mutant: the whole stream checked."""
    wind = _wind(tmp_path / "w.nc", missing=(20,), time_averaging="instant")
    info, ran = _both(_windy(tmp_path, wind))
    assert info.code == ran.code == 0 and not [t for t in ran.warned if "lie between" in t]


@pytest.mark.parametrize("days, usual", [((0, 1, 3), "1"), ((0, 31, 59), None), ((0, 2), None)])
def test_what_a_gap_is(days, usual):
    """Of two intervals the shorter is the usual one; months are even.  Mutant: the mean of the
    two."""
    from kelp.readers import missing_records
    text = missing_records([86400.0 * d for d in days], str)
    assert text == (usual and f"2 days lie between the stamps 1 and 2, usually {usual}")


# ---------------------------------------------------------------------------
# the eddy-induced velocity
# ---------------------------------------------------------------------------

def test_a_gap_in_the_eddy_velocity():
    """Snapshots and windows, refused and filled; snapshots that the currents do not reach go.
    Mutants: the line drawn without a word; the whole series of snapshots checked."""
    from tests import test_eddy_velocity_time as eddies
    stamps = np.delete(eddies.every_day("2005-02-01", 7), 3)
    want = eddies.every_day("2005-02-02", 3)

    def attach(clock, fill, want=want):
        from kelp.readers._eddy import attach_eddy_velocity
        config = eddies._config("instant", eddies.eddy(**clock))
        config.data.fill_gaps = fill
        ds = xr.Dataset({"unod": ("time", np.zeros(want.size))}, {"time": ("time", want)})
        attach_eddy_velocity(ds, eddies.Memory(stamps, np.arange(6.0)), eddies.MESH, config)

    for clock in ({"time_averaging": "instant"}, {"time_stamp": "instant", "time_window": "1 d"}):
        with pytest.raises(ValueError, match=f"^{eddies.HEAD}.*data.fill_gaps: true"):
            attach(clock, False)
        with pytest.warns(RuntimeWarning, match="data.fill_gaps: (2 days lie|no record covers)"):
            attach(clock, True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        attach({"time_averaging": "instant"}, False, eddies.every_day("2005-02-01", 2))


# ---------------------------------------------------------------------------
# windows declared by the files or the options
# ---------------------------------------------------------------------------

def _axis(files, fill, stamp=None, window=None):
    from kelp.readers.fesom14._timeaxis import TimeOptions, resolve_axis
    return resolve_axis(files, TimeOptions(stamp, window, fill_gaps=fill), variable="uo")


@pytest.mark.parametrize("split", [False, True])
def test_windows_of_an_output_schedule(split):
    """January, February and April of 1948, in one file or in two jobs: every record keeps its own
    window.  Mutant: the window of April begun in March."""
    from tests.test_fesom14_timeaxis import iso_w, raw
    files = ([raw("a.nc", "1948-01-01", [31, 59]), raw("b.nc", "1948-04-01", [30])] if split
             else [raw("a.nc", "1948-01-01", [31, 59, 120])])
    with pytest.raises(ValueError, match="data.fill_gaps: true"):
        _axis(files, False)
    assert iso_w(_axis(files, True).windows)[1:] == [
        ("1948-02-01T00:00:00", "1948-03-01T00:00:00"),
        ("1948-04-01T00:00:00", "1948-05-01T00:00:00")]


@pytest.mark.parametrize("days", [(0, 2), (0, 2, 4, 5)])
def test_a_declared_gap_is_told_whatever_the_intervals(days):
    """Two records, or more wide intervals than usual ones.  Mutant: told by the median only."""
    from tests.test_fesom14_timeaxis import plain
    days = plain("a.nc", "days since 1950-01-01", list(days))
    for stamp in ("start", "instant"):
        with pytest.warns(RuntimeWarning, match="data.fill_gaps: no record covers"):
            _axis([days], True, stamp, "1 d")


def test_a_long_first_window_is_no_gap(tmp_path):
    """Windows that touch hold every record, whatever their lengths.  Mutant: the intervals of
    resolved records looked at."""
    from kelp.core.config import AppConfig, DataConfig, MeshConfig
    from kelp.readers import check_missing_records
    ds = xr.Dataset(coords={"time": np.datetime64("2001-01-01", "s")
                            + (86400 * np.array([45, 105, 135.5])).astype("timedelta64[s]")})
    for kind, told in (("fesom14", False), ("fesom2", True)):
        config = AppConfig(mesh=MeshConfig(type=kind),
                           data=DataConfig(time_averaging=None if kind == "fesom14" else "instant"))
        assert bool(check_missing_records(config, ds)) == told


def test_a_wrong_window_is_no_gap():
    """Daily records and a window of an hour: refused with the key too.  Mutant: accepted."""
    from tests.test_fesom14_timeaxis import plain
    days = plain("a.nc", "days since 1950-01-01", [0, 1, 2, 3])
    for stamp in ("start", "instant"):
        with pytest.raises(ValueError, match="check data.time_window first"):
            _axis([days], True, stamp, "1 h")


def test_the_cycle_of_months_with_one_missing():
    """The year repeats after a year, also without its April.  Mutant: the sum of the windows."""
    from kelp.core.config import DataConfig
    from kelp.readers import apply_time_options, exact_cycle, extract_time_info
    months = np.delete(np.arange("2001-01", "2002-01", dtype="datetime64[M]"), 3)
    ds = xr.Dataset(coords={"time": months.astype("datetime64[ns]")})
    data = DataConfig(ncinput="a", time_stamp="start", time_window="calendar_month", fill_gaps=True)
    ds = apply_time_options(ds, data, "fesom2")
    period, seam = exact_cycle(ds, extract_time_info(ds)[0], 11)
    assert period == 365 * DAY and seam == 31 * DAY


@pytest.mark.parametrize("window", ["1 d", None])
def test_a_gap_before_the_last_record_is_not_repeated(window):
    """Days 1, 2, 3 and 5 of a cycle of five days, as means and as snapshots.  Mutant: the last
    interval repeated between two passes (six days)."""
    from kelp.core.config import DataConfig
    from kelp.readers import apply_time_options, exact_cycle, extract_time_info
    ds = xr.Dataset(coords={"time": np.array(["2001-01-01", "2001-01-02", "2001-01-03",
                                              "2001-01-05"], dtype="datetime64[ns]")})
    if window:
        ds = apply_time_options(ds, DataConfig(ncinput="a", time_stamp="start", time_window=window,
                                               fill_gaps=True), "fesom2")
    assert exact_cycle(ds, extract_time_info(ds)[0], 4) == (5 * DAY, DAY)
    even = ds.isel(time=slice(3))
    assert exact_cycle(even, extract_time_info(even)[0], 3) is None


def test_a_flow_sampler_refuses_what_the_run_refuses(tmp_path):
    """Mutant: the sampler left out."""
    from kelp.statistics.velocity import FlowSampler
    time = {"start_time_idx": None, "start_date": "2010-01-03", "n_steps": 96}
    case = _ocean(tmp_path / "in")
    with pytest.raises(ValueError, match="a record is missing"):
        FlowSampler(_config(tmp_path / "r", case, time=time))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        FlowSampler(_config(tmp_path / "f", case, time=time, fill_gaps=True)).close()
    assert len([w for w in caught if "2 days lie between" in str(w.message)]) == 1
