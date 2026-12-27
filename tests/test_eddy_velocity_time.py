"""``data.eddy_velocity``: between which of its records each record of the current lies.

The eddy-induced velocity has files, stamps and a cadence of its own (yearly means beside daily
ones).  Here: the place of its records on the clock of the run, the time they cover, what a run
outside it is told, and the two records that are kept.  Reading and adding them is the reader's
(``test_eddy_velocity_fesom2.py``): in most tests here a stub stands in for it.  Only synthetic
data.
"""
from __future__ import annotations

import sys
import warnings
from types import SimpleNamespace

import cftime
import numpy as np
import pytest
import xarray as xr

from kelp.core.config import AppConfig, DataConfig, MeshConfig
from kelp.readers.fesom2 import Fesom2Reader
from tests._info_refusal import refusal
from tests import _shelf_case as shelf_case
from tests._eddy_case import add_eddy, eddy

HEAD = "data.eddy_velocity: "
SEED = [[0.4, 60.2, 30.0]]
MESH = SimpleNamespace(sigma=np.array([0.0, 10.0]))
DAY = 86400.0


def days(*texts):
    return np.array(texts, dtype="datetime64[ns]")


def every_day(first, n):
    return np.datetime64(first, "ns") + np.arange(n) * np.timedelta64(1, "D")


class Memory:
    """A reader whose eddy records are ``values`` (one number each) at ``stamps`` in memory."""

    def __init__(self, stamps, values, calendar="standard"):
        if np.asarray(stamps).dtype.kind == "M":
            stamps = [cftime.datetime(t.year, t.month, t.day, t.hour, t.minute, t.second,
                                      calendar=calendar)
                      for t in np.asarray(stamps).astype("datetime64[s]").tolist()]
        units = "seconds since 1950-01-01 00:00:00"
        time = xr.Variable("time", np.atleast_1d(cftime.date2num(stamps, units, calendar)),
                           {"units": units, "calendar": calendar})
        a = np.asarray(values, dtype=float)[:, None, None]
        self.file = xr.Dataset({n: (("time", "nz1", "nod2"), k * a) for k, n in
                                ((1, "bolus_u"), (2, "bolus_v"), (3, "bolus_w"))}, {"time": time})
        self.reads, self.closed = [], []

    def open_eddy_velocity(self, spec, paths, mesh, mode_cfg, currents):
        from kelp.readers.streams import combine_source_variables
        ds, found = combine_source_variables(spec, list(self.file), lambda path: self.file,
                                             files=["memory"])
        ds.set_close(lambda: self.closed.append("eddy"))
        return ds, found[0]

    def read_eddy_record(self, ds, index, spec, mesh, mode_cfg, layout, dtype):
        self.reads.append(index)
        return tuple(ds[n].values[index].astype(dtype) for n in ds.data_vars)


def _config(averaging="instant", block=None, **time) -> AppConfig:
    config = AppConfig(mesh=MeshConfig(type="fesom2"),
                       data=DataConfig(ncinput="none", time_averaging=averaging,
                                       eddy_velocity=block or eddy()))
    for key, value in time.items():
        setattr(config.time, key, value)
    return config


def _attach(reader, times, averaging="instant", **block):
    """Currents with the records ``times``, the eddy records of ``reader`` attached."""
    from kelp.readers._eddy import attach_eddy_velocity
    ds = xr.Dataset({"unod": ("time", np.zeros(len(times)))}, {"time": ("time", times)})
    ds.set_close(lambda: reader.closed.append("currents"))
    return attach_eddy_velocity(ds, reader, MESH, _config(averaging, eddy(**block)))


def _positions(ds) -> np.ndarray:
    from kelp.readers._eddy import EDDY_POSITION
    return ds[EDDY_POSITION].values


def _values(ds) -> list:
    """``bolus_u`` at every record of the currents, through the kept records."""
    from kelp.readers._eddy import eddy_source
    out = []
    for p in _positions(ds):
        u, v, w = eddy_source(ds).at(p, MESH, None, "node", np.float64)
        assert v == pytest.approx(2 * u) and w == pytest.approx(3 * u)
        out.append(float(u[0, 0]))
    return out


# ---------------------------------------------------------------------------
# the clock
# ---------------------------------------------------------------------------

#: means of 2010, 2011 and 2012, stamped at their ends: middles 2010-07-02 12:00, 2011-07-02 12:00
#: and (a leap year) 2012-07-02 00:00
YEARS, OF_YEARS = days("2011-01-01", "2012-01-01", "2013-01-01"), (1.0, 3.0, 7.0)


def test_positions_of_yearly_records():
    """Linear between the middles of the years, the end record before the first and after the last.
    Mutants: the records at their stamps; the line prolonged instead of the end record held."""
    ds = _attach(Memory(YEARS, OF_YEARS),
                 days("2010-03-01", "2011-01-01", "2011-07-02T12", "2012-01-01", "2012-12-31T12"))
    p = _positions(ds)
    assert p.tolist() == pytest.approx([0.0, 0.5, 1.0, 1 + 182.5 / 365.5, 2.0], abs=1e-12)
    assert (p[0], p[2], p[4]) == (0.0, 1.0, 2.0)
    assert _values(ds) == pytest.approx([1.0, 2.0, 3.0, 4.997264, 7.0], abs=1e-6)


def test_daily_means_against_yearly():
    """A daily mean stamped 2011-01-02 00:00 is the current of 2011-01-01 12:00.
    Mutant: the stamp of the current taken as it stands, 2.005479."""
    ds = _attach(Memory(YEARS, OF_YEARS), every_day("2011-01-02", 3), "mean")
    assert _values(ds) == pytest.approx([1 + 2 * d / 365 for d in (183, 184, 185)], abs=1e-9)
    assert _values(ds)[0] == pytest.approx(2.002740, abs=1e-6)


def test_the_same_stamps():
    """Monthly means of both, stamped a model step before the end of the month: record on record,
    to the last bit.
    Mutant: the shift to the middle of the window left out for one of the two."""
    ends = np.arange("2003-02", "2006-02", dtype="datetime64[M]").astype("datetime64[s]")
    stamps = (ends - np.timedelta64(2400, "s")).astype("datetime64[ns]")
    ds = _attach(Memory(stamps, np.arange(36.0)), stamps, "mean")
    assert _positions(ds).tolist() == list(range(36))


@pytest.mark.parametrize("calendar, stamps, at, expected", [
    ("noleap", [(2004, 1, 1), (2005, 1, 1)], (2004, 3, 1), 241.5 / 365),
    ("360_day", [(2005, 1, 1), (2006, 1, 1)], (2005, 2, 30), 239 / 360),
], ids=["noleap", "360"])
def test_calendars(calendar, stamps, at, expected):
    """Years of 365 and of 360 days, counted by hand.
    Mutant: the dates counted in the Gregorian calendar, 243/366 for the first."""
    def date(*ymd):
        return cftime.datetime(*ymd, calendar=calendar)
    ds = _attach(Memory([date(*s) for s in stamps], (0.0, 1.0), calendar), [date(*at)])
    assert _values(ds) == pytest.approx([expected], abs=1e-12)


def test_clock_by_stamp_and_window():
    """Stamps at the start of calendar years: the middles and the edges of the windows are known.
    Mutant: the cover taken from stamp to stamp, as for snapshots."""
    from kelp.readers._eddy import eddy_source
    block = {"time_stamp": "start", "time_window": "calendar_year"}
    ds = _attach(Memory(days("2010-01-01", "2011-01-01"), (1.0, 3.0)),
                 days("2010-01-01", "2010-07-02T12", "2011-01-01", "2011-07-02T12", "2012-01-01"),
                 **block)
    assert _positions(ds).tolist() == pytest.approx([0.0, 0.0, 0.5, 1.0, 1.0], abs=1e-12)
    assert eddy_source(ds).covered == (0.0, 730 * DAY)


def test_means_with_a_gap_are_refused():
    """Monthly means without one month, daily means without one day: the middles of their windows
    are not known.  The same months as snapshots, or by stamp and window up to the gap, go; the
    regular ones without a word on the middle of a month.
    Old source: the gap is bridged and the record behind it put half a month early."""
    months = np.arange("2005-02", "2005-09", dtype="datetime64[M]").astype("datetime64[ns]")
    for stamps in (np.delete(months, 3), np.delete(every_day("2005-02-01", 7), 3)):
        reader = Memory(stamps, np.arange(6.0))
        with pytest.raises(ValueError, match=f"^{HEAD}time_averaging: mean needs regular") as said:
            _attach(reader, every_day("2005-02-02", 3))
        assert "between records 2 and 3 " in str(said.value)
        # the windows of a fixed length would refuse the gap too: not named as a way out
        assert ("time_window" in str(said.value)) == (stamps[1] - stamps[0] > np.timedelta64(9, "D"))
        assert sorted(reader.closed) == ["currents", "eddy"]
        _attach(Memory(stamps, np.arange(6.0)), every_day("2005-02-02", 3),
                time_averaging="instant")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _attach(Memory(months, np.arange(7.0)), every_day("2005-02-02", 3))


def _bounded(stamps, edges) -> Memory:
    """Yearly means with ``time_bounds``, as the model writes them since late 2026."""
    reader = Memory(stamps, OF_YEARS)
    units = reader.file["time"].attrs["units"]
    reader.file = reader.file.assign_coords(time_bounds=(("time", "nv"), np.stack(
        [cftime.date2num([cftime.datetime(y + k, 1, 1) for y in edges], units, "standard")
         for k in (0, 1)], axis=1).astype(float)))
    reader.file["time"].attrs["bounds"] = "time_bounds"
    return reader


def test_stamps_at_the_middle_of_the_window():
    """The time bounds of the files say that the stamps are the middles: the default clock, which
    takes them as ends, warns; with the keys the text names the records lie right, without a word.
    Stamps at the ends with the same bounds: no word.
    Old source: half a year early without a warning."""
    from kelp.readers._eddy import eddy_source
    middles, years = days("2010-07-02T12", "2011-07-02T12", "2012-07-02"), (2010, 2011, 2012)
    currents = every_day("2011-06-01", 3)
    with pytest.warns(RuntimeWarning, match="put it at the CENTRE") as said:
        early = _attach(_bounded(middles, years), currents)
    assert "Set data.eddy_velocity.time_stamp: centre and data.eddy_velocity.time_window" in str(
        said[0].message)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        right = _attach(_bounded(middles, years), currents, time_stamp="centre",
                        time_window="calendar_year")
        ends = _attach(_bounded(YEARS, years), currents)
    assert _positions(right) == pytest.approx(_positions(ends), abs=1e-12)
    assert np.all(_positions(early) > _positions(right) + 0.4)
    assert eddy_source(right).covered[1] - eddy_source(right).covered[0] == 1096 * DAY


def test_snapshots_cover_from_the_first_to_the_last():
    from kelp.readers._eddy import eddy_source
    ds = _attach(Memory(days("2010-01-01", "2010-01-05"), (1.0, 3.0)), every_day("2010-01-02", 2),
                 time_averaging="instant")
    assert _positions(ds).tolist() == [0.25, 0.5]
    assert eddy_source(ds).covered == (-DAY, 3 * DAY)


@pytest.mark.parametrize("stamps, stamp, longest", [
    # means of the months of 2005: January is 3 days longer than February
    (days("2005-02-01", "2005-03-01", "2005-04-01"), "2005-01-02T00:00", 7),
    # a model step of 40 min: the last stamp of a window lies one step before its end; 2004 is a
    # leap year, 2005 is not
    (days("2004-12-31T23:20", "2005-12-31T23:20", "2006-12-31T23:20"), "2004-01-01T23:20", 5),
    # the second year is the longer one
    (days("2003-12-31T23:20", "2004-12-31T23:20", "2005-12-31T23:20"), "2003-01-01T23:20", 6),
], ids=["months", "leap-first", "leap-second"])
def test_start_of_the_first_window(stamps, stamp, longest):
    """The start of the first window stands in no file: the current of its first day is covered, one
    ``longest`` days earlier is not.
    Mutant: no allowance; the cover then starts on 2005-01-04 or 2004-01-01 23:20."""
    from kelp.readers._eddy import eddy_source
    ds = _attach(Memory(stamps, (1.0, 2.0, 3.0)), every_day(stamp, 4), "mean")
    first = -0.5 * DAY              # the middle of the first day, counted from its stamp
    low, high = eddy_source(ds).covered
    assert first - longest * DAY < low <= first
    assert high == (stamps[-1] - np.datetime64(stamp, "ns")) / np.timedelta64(1, "s")
    assert _positions(ds).tolist() == [0.0] * 4


def test_two_records_beyond_the_cover_are_held():
    """A run reads the record behind its end, PCHIP the next two: they get the end record, those
    farther out nothing.  Records of the current that all lie beside the cover too.
    Mutants: nothing beyond the cover; two intervals counted as the median of the months."""
    from kelp.readers._eddy import record_positions
    t = np.arange(10.0) * DAY
    got = record_positions(np.array([3.5, 4.5]) * DAY, (3 * DAY, 5 * DAY), t)
    assert np.isnan(got).tolist() == [True] + [False] * 7 + [True] * 2
    assert got[1:8].tolist() == [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
    # 30, 31 and 31 days; the cover ends at the first of July
    months = np.cumsum([0, 30, 31, 31, 30]) * DAY
    got = record_positions(np.array([0.0, 30.0]) * DAY, (0.0, 30 * DAY), months)
    assert np.isnan(got).tolist() == [False] * 4 + [True]
    # days of eddy records between two months of the current
    got = record_positions(np.array([10.0, 20.0]) * DAY, (9 * DAY, 21 * DAY), months)
    assert got[:2].tolist() == [0.0, 1.0]


# ---------------------------------------------------------------------------
# the source
# ---------------------------------------------------------------------------

def test_one_record_alone():
    """One record is constant, whatever its stamp, also under a repeating run.
    Mutant: the cover of a mean asked for: a run in another year refused."""
    from kelp.readers._eddy import eddy_source, refuse_outside_eddy_records
    for block in ({}, {"time_averaging": "instant"},
                  {"time_stamp": "end", "time_window": "calendar_year"}):
        ds = _attach(Memory(days("2001-01-01"), (5.0,)), every_day("2010-01-02", 4), "mean",
                     **block)
        assert _positions(ds).tolist() == [0.0] * 4 and _values(ds) == [5.0] * 4
        assert eddy_source(ds).covered == (-np.inf, np.inf)
        for repeat in ("stop", "cycle"):
            refuse_outside_eddy_records(
                _config("mean", on_exhausted=repeat), ds, start_idx=0, sim_time_start=None,
                file_times=np.arange(4) * DAY, n_time_total=4, temporal_interp=True, dt=3600.0,
                cyc=None, n_steps=72)


def test_window_of_a_prefetch():
    """Records 3 to 5 read into memory: the first of them has the velocity of record 3.
    Mutant: the position found again from the index within the window."""
    from kelp.readers._eddy import EDDY_POSITION, eddy_source
    ds = _attach(Memory(YEARS, OF_YEARS), every_day("2011-01-02", 8), "mean")
    window = ds.isel(time=slice(3, 6)).load()
    at = [eddy_source(d).at(d[EDDY_POSITION].values[i], MESH, None, "node", np.float64)[0]
          for d, i in ((window, 0), (ds, 3), (ds, 0))]
    assert at[0] == at[1] != at[2]


def test_two_records_are_kept():
    """A record is read once while the current moves between it and the next, on and back; another
    layout or precision reads anew.
    Mutant: one record kept."""
    from kelp.readers._eddy import eddy_source
    reader = Memory(days("2010-01-01", "2010-01-02", "2010-01-03"), (1.0, 3.0, 7.0))
    source = eddy_source(_attach(reader, every_day("2010-01-01", 3), time_averaging="instant"))
    got = [float(source.at(p, MESH, None, "node", np.float64)[0][0, 0])
           for p in (0.1, 0.4, 0.9, 1.0, 1.2, 0.9)]
    assert got == pytest.approx([1.2, 1.8, 2.8, 3.0, 3.8, 2.8])
    assert reader.reads == [0, 1, 2, 0]
    assert len(source._held) == 2
    u = source.at(0.9, MESH, None, "node", np.float32)[0]
    assert u.dtype == np.float32 and u[0, 0] == pytest.approx(2.8)
    source.at(0.9, MESH, None, "element", np.float32)
    source.at(0.9, MESH, SimpleNamespace(max_levels=2), "element", np.float32)
    assert reader.reads[4:] == [0, 1] * 3
    with pytest.raises(ValueError, match=f"^{HEAD}a record of the current lies outside"):
        source.at(np.nan, MESH, None, "node", np.float64)


def test_files_are_closed():
    """``close`` closes the currents and the eddy files; a refusal while they are attached too, and
    the dataset given in keeps its attributes.
    Mutant: ``set_close`` before ``assign_coords``."""
    reader = Memory(YEARS, OF_YEARS)
    _attach(reader, every_day("2011-01-02", 3)).close()
    assert reader.closed == ["currents", "eddy"]
    other = Memory([cftime.datetime(2011, 1, 1, calendar="noleap")], (1.0,), "noleap")
    with pytest.raises(ValueError, match=f"^{HEAD}.*calendar"):
        _attach(other, every_day("2011-01-02", 3))
    assert sorted(other.closed) == ["currents", "eddy"]


# ---------------------------------------------------------------------------
# runs outside the records
# ---------------------------------------------------------------------------

def _outside(ds, *, start=0, at=None, days=0.0, dt=3600.0, direction=1, interp=True, **time):
    """What the refusal says for a run on ``ds``, None when it goes."""
    from kelp.readers import extract_time_info
    from kelp.readers._eddy import refuse_outside_eddy_records
    config = _config("instant", **time)
    config.mode.time_dir = direction
    times = extract_time_info(ds)[0]
    try:
        refuse_outside_eddy_records(
            config, ds, start_idx=start, sim_time_start=None if at is None else at * DAY,
            file_times=times, n_time_total=times.size, temporal_interp=interp, dt=dt, cyc=None,
            n_steps=round(days * DAY / dt))
    except ValueError as exc:
        return str(exc)
    return None


def test_what_a_run_reaches():
    """Records of the current at noon of 1 to 8 January, eddy records that cover 3 and 4 January:
    forward, backward, from between two records, without reaching one, record by record, several
    realizations.
    Mutants: only the start checked; the direction left out; the records of the first realization
    alone; a run between two records not asked."""
    ds = _attach(Memory(days("2010-01-04", "2010-01-05"), (1.0, 2.0)),
                 every_day("2010-01-01T12", 8))
    for run in ({"start": 2, "days": 1}, {"start": 3, "days": 1, "direction": -1},
                {"start": 2, "days": 1.9}, {"start": 1, "at": 1.1, "days": 2.8},
                {"start": 3, "at": 3.2, "days": 0.5}, {"start": 1, "at": 1.2, "days": 0.5},
                {"start": 2, "days": 1, "dt": DAY, "interp": False},
                {"start": 3, "days": 1, "dt": DAY, "interp": False, "direction": -1},
                {"start": 2, "days": 0.5, "num_runs": 2, "run_interval": 1}):
        assert _outside(ds, **run) is None, run
    for run, day in (({"start": 1, "days": 1}, 2), ({"start": 2, "days": 2}, 5),
                     ({"start": 2, "days": 4}, 5), ({"start": 3, "days": 3, "direction": -1}, 2),
                     ({"start": 5, "days": 1, "direction": -1}, 6),
                     ({"start": 4, "at": 4.2, "days": 0.5}, 5),
                     ({"start": 0, "at": 0.2, "days": 0.5}, 1),
                     ({"start": 2, "days": 2, "dt": DAY, "interp": False}, 5),
                     ({"start": 3, "days": 2, "dt": DAY, "interp": False, "direction": -1}, 2),
                     ({"start": 3, "days": 0.5, "num_runs": 2, "run_interval": 1}, 5)):
        said = _outside(ds, **run)
        assert said is not None, run
        assert f" 2010-01-0{day} 12:00:00;" in said, (run, said)
    assert "realization 1 reads the current of" in said
    assert _outside(ds, start=2, days=1, on_exhausted="cycle").count("2010-01-01 12:00:00") == 1


def _yaml(shelf, folder, block, **sections):
    return shelf_case.config(shelf, folder, SEED, data={"eddy_velocity": block}, **sections)


@pytest.fixture(scope="module")
def shelf(tmp_path_factory):
    return shelf_case.build(tmp_path_factory.mktemp("shelf"))


def _run_and_info(path):
    """The one refusal of ``kelp run`` and ``kelp info``; no output file."""
    from kelp.cli.main import main
    with refusal(ValueError) as said, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main(["run", str(path)])
    info = shelf_case.kelp("info", path)
    assert info.code == 1
    assert info.err.splitlines()[-1] == f"error: {said.value}"
    assert sorted(p.name for p in path.parent.iterdir()) == ["run.yaml", "seeds.dat"]
    return str(said.value)


def test_outside_is_refused_before_any_output(shelf, tmp_path):
    """Eight days of currents, two of eddy velocity.  A run of six days and a repeating one are
    refused by run, info and ``FlowSampler`` alike, a run of one day goes.
    Mutants: only the start checked; the repeated records not asked; the call missing in one of
    the three."""
    from kelp.statistics.velocity import FlowSampler
    block = eddy(path=str(add_eddy(shelf, 0.1, folder=tmp_path / "eddy",
                                   stamps=days("2010-01-02", "2010-01-03"))))
    start = {"start_date": "2010-01-02T00:00:00", "start_time_idx": None}
    path = _yaml(shelf, tmp_path / "long", block, n_steps=144, time=start)
    said = _run_and_info(path)
    assert said == (f"{HEAD}its 2 records cover 2010-01-01 00:00:00 to 2010-01-03 00:00:00 "
                    "(time_averaging: mean), but the run reads the current of 2010-01-03 12:00:00; "
                    "valid: a run inside that time, files of the eddy-induced velocity for the "
                    "whole run, or one record alone, which stays constant")
    with pytest.raises(ValueError) as sampler, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        FlowSampler(str(path))
    assert str(sampler.value) == said
    said = _run_and_info(_yaml(shelf, tmp_path / "cycle", block, n_steps=24,
                               time={"on_exhausted": "cycle"}))
    assert "cycle repeats every record of the currents, also that of 2010-01-03 12:00:00" in said
    path = _yaml(shelf, tmp_path / "short", block, n_steps=24, time=start)
    assert shelf_case.kelp("info", path).code == shelf_case.kelp("run", path).code == 0
    with FlowSampler(str(path)):
        pass


@pytest.mark.parametrize("numerics", [{}, {"temporal_reconstruction": "pchip"},
                                      {"prefetch_size": 3}], ids=["linear", "pchip", "window"])
def test_the_record_behind_the_end(shelf, tmp_path, numerics):
    """The run ends on 4 January 18:00, the eddy records at midnight: the last steps still ask for
    the current of 5 January, PCHIP for that of 6 January.
    Mutants: no value beyond the cover; one record beyond it."""
    folder = add_eddy(shelf, 0.1, folder=tmp_path / "eddy", stamps=every_day("2010-01-02", 4))
    path = _yaml(shelf, tmp_path / "run", eddy(path=str(folder)), n_steps=78, numerics=numerics)
    assert shelf_case.kelp("run", path).code == 0


def test_messages_name_the_block(shelf, tmp_path):
    """What the machinery of the streams refuses begins with the name of the block.
    Old source: AttributeError or ``data.aux_streams.eddy_velocity``."""
    empty = tmp_path / "empty"
    empty.mkdir()
    noleap = add_eddy(shelf, folder=tmp_path / "noleap", calendar="noleap")
    one = str(add_eddy(shelf, folder=tmp_path / "one") / "bolus_u.fesom.2010.nc")
    for name, path, text in (("a", empty, "yearly layout"), ("b", one, "'bolus_v' is in none"),
                             ("c", noleap, "of different classes"),
                             ("d", tmp_path / "x_*.nc", "matches no file")):
        said = _run_and_info(_yaml(shelf, tmp_path / name, eddy(path=str(path))))
        assert said.startswith(HEAD) and text in said and "data.aux_streams" not in said, said


@pytest.mark.parametrize("stamps, block, text", [
    (("2009-12-31T23:20", "2010-12-31T23:20"), {"time_stamp": "end"}, "does not sit on"),
    (("2009-01-01", "2010-01-01"), {"time_stamp": "centre"}, "data.eddy_velocity.time_window"),
    (("2009-01-01", "2010-01-01"), {"time_offset": "+1 fortnight"}, "duration"),
    (("2009-01-01", "2010-01-01"), {"time_stamp": "end", "time_window": None}, "is not: the"),
], ids=["off-the-boundary", "centre-on-end-stamps", "offset", "stamp-without-window"])
def test_a_refusal_about_stamps_names_the_keys_of_the_block(stamps, block, text):
    """The text of the shared time code, with the keys of this block and not those of the currents.
    Old source: ``data.time_stamp``, ``data.time_window``, ``data.time_offset``."""
    reader = Memory(days(*stamps), (1.0, 2.0))
    with pytest.raises(ValueError) as said:
        _attach(reader, every_day("2010-01-01", 2), time_averaging=None,
                **{"time_window": "calendar_year", **block})
    said = str(said.value)
    assert said.startswith(HEAD) and text in said, said
    assert "data.eddy_velocity.time_" in said and "data.time_" not in said, said


def test_without_the_block_nothing_is_attached(shelf, tmp_path, monkeypatch):
    """A whole run, ``kelp info`` and the sampler without the block: no coordinate, no import.
    Mutant: the import outside the condition in one of the places."""
    from kelp import readers
    from kelp.statistics.velocity import FlowSampler
    seen, plain = [], Fesom2Reader.read_velocities

    def read(ds, *args, **kw):
        seen.append((set(ds.coords), set(ds.attrs)))
        return plain(ds, *args, **kw)
    monkeypatch.setattr(Fesom2Reader, "read_velocities", staticmethod(read))
    monkeypatch.delitem(sys.modules, "kelp.readers._eddy", raising=False)
    monkeypatch.delattr(readers, "_eddy", raising=False)
    path = shelf_case.config(shelf, tmp_path, SEED, n_steps=2,
                             time={"start_date": "2010-01-02T00:00:00", "start_time_idx": None})
    assert shelf_case.kelp("info", path).code == shelf_case.kelp("run", path).code == 0
    with FlowSampler(str(path)):
        pass
    assert "kelp.readers._eddy" not in sys.modules
    assert seen and not any("eddy" in name for names in seen for group in names for name in group)
