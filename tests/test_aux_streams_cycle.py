"""Auxiliary streams under ``time.on_exhausted: cycle``: they repeat with the ocean.

``cycle`` repeats the run's own records with a period P (their span and the last interval, or the
sum of the averaging windows).  A stream then serves the records of one period, repeated with the
same P, so wind, ice and light stay in phase with the ocean; between the last record of a pass and
the first of the next one it is interpolated linearly, as the ocean is.

The reference of most tests is a second run under ``stop`` on files into which the test wrote the
same records several times over: the tracks must be equal bit for bit.  Only synthetic files in
``tmp_path``.  Each test names the mutants that turn it red.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import kelp.tracking as T
from kelp.engine import streams as st
from tests._bitwise import assert_bitwise
from tests.test_aux_streams_cache import _run
from tests.test_aux_streams_time import ORIGIN, _info, _run_refused, _stream_yaml, _yaml

H = 3600.0
DAY = 86400.0
#: the ocean of most cases: 8 records, 3 h apart, so a period of one day
N, STEP = 8, 3 * H
LAT = np.arange(60.0, 85.1, 5.0)
LON = np.arange(-20.0, 30.1, 5.0)


@pytest.fixture(scope="module", autouse=True)
def _drivers(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.getbasetemp() / "cycle_drivers"))
        yield


@pytest.fixture(autouse=True)
def probes(monkeypatch):
    """``stage_probe`` (a vector at every stage) and ``stream_probe`` (a scalar at the step
    start)."""
    from kelp.engine import registry
    from tests._stage_probe import StageProbe
    from tests.test_aux_streams_time import StreamProbe
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(StageProbe)
    registry.register_module(StreamProbe)


def _time(seconds):
    return {"time": ("time", np.asarray(seconds, dtype=np.float64),
                     {"units": ORIGIN, "calendar": "standard"})}


def _repeated(values, seconds, period, passes):
    """``(values, seconds)`` written out for the passes ``passes`` (a range)."""
    return (np.concatenate([values for _ in passes]),
            np.concatenate([np.asarray(seconds) + k * period for k in passes]))


def _ocean(path, seconds=np.arange(N) * STEP, *, period=DAY, passes=range(1), speed=0.3):
    """``(mesh, data, seeds)``: a FESOM2 patch whose node velocities differ in every record."""
    from tests._sea_ice_meshes import lonlat_mesh
    from tests._sea_ice_synth import write_fesom2_mesh, write_seeds
    path = Path(path)
    mesh = lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)
    mp = write_fesom2_mesh(path.parent / f"{path.stem}_mesh", mesh)
    rng = np.random.default_rng(1)
    uv = rng.uniform(-speed, speed, (len(seconds), 2, mesh.n_nodes))
    uv, seconds = _repeated(uv, seconds, period, passes)
    xr.Dataset({"u": (("time", "nod2"), uv[:, 0]), "v": (("time", "nod2"), uv[:, 1])},
               coords=_time(seconds)).to_netcdf(path)
    return mp, path, write_seeds(path.parent / "seeds.dat", [(1.0, 71.0), (0.7, 70.6)])


def _winds(n, seed=2):
    return np.random.default_rng(seed).uniform(-10.0, 10.0, (n, 2, LAT.size, LON.size))


def _wind(path, seconds, values=None, *, period=DAY, passes=range(1), **entry):
    """The wind records ``values`` at ``seconds``; the entry of the stream."""
    values = _winds(len(seconds)) if values is None else values
    values, seconds = _repeated(values, seconds, period, passes)
    dims = ("time", "lat", "lon")
    xr.Dataset({"u10": (dims, values[:, 0], {"units": "m s-1"}),
                "v10": (dims, values[:, 1], {"units": "m s-1"})},
               coords={**_time(seconds), "lat": ("lat", LAT, {"units": "degrees_north"}),
                       "lon": ("lon", LON, {"units": "degrees_east"})}).to_netcdf(path)
    return _stream_yaml(path, {"u10": "u10", "v10": "v10"}, **entry)


#: hourly wind in the middle of the hour
HOURLY = (np.arange(24) + 0.5) * H


def _config(tmp, ocean, wind, *, out="out.nc", cycle=True, start=0, n_steps=10, modules=None,
            numerics=None, mode=None, time=None):
    """The configuration of a run whose particles move with the ocean and 5 % of the wind."""
    return _yaml(tmp, *ocean, out=out, streams={"atmos": wind},
                 numerics={"dt": H, **(numerics or {})}, mode=mode,
                 time={"start_time_idx": start, "n_steps": n_steps,
                       "on_exhausted": "cycle" if cycle else "stop", **(time or {})},
                 modules=modules or {"stage_probe": {"stream": "atmos", "alpha": 0.05}})


def _tracks(path):
    with xr.open_dataset(path, decode_times=False) as ds:
        return {name: ds[name].values.copy() for name in ("lon", "lat", "status")}


def _same(got, want, label=""):
    got, want = _tracks(got), _tracks(want)
    for name in want:
        assert_bitwise(got[name], want[name], f"{label}{name}")
    # the case holds: the particles move in every record
    assert (np.abs(np.diff(want["lon"], axis=-1)).max(axis=-1) > 0).all()
    return want


def _pair(tmp, passes, *, start, wind=HOURLY, **kw):
    """The run on one pass under ``cycle`` (from record ``start``) and the run under ``stop`` on
    files that hold ``passes`` written out: the paths of their stores."""
    first = -passes[0] * N
    _run(_config(tmp, _ocean(tmp / "o1.nc"), _wind(tmp / "w1.nc", wind), start=start, out="a.nc",
                 **kw))
    _run(_config(tmp, _ocean(tmp / "o3.nc", passes=passes),
                 _wind(tmp / "w3.nc", wind, passes=passes), start=first + start, cycle=False,
                 out="b.nc", **kw))
    return tmp / "a.nc", tmp / "b.nc"


# ---------------------------------------------------------------------------
# the same run on files with the passes written out
# ---------------------------------------------------------------------------

def test_cycled_run_equals_the_same_run_on_repeated_files(tmp_path):
    """RK4, 60 hourly steps from 03:00 of the first day, over three days: ocean and wind of one
    day under ``cycle`` against files with four days written out, bit for bit.

    Mutants: the record of the unrolled axis read without its record of the file -> red (no such
    record); the period of the stream one of its intervals off -> red."""
    _same(*_pair(tmp_path, range(4), start=1, n_steps=60))


def test_cycled_backward_run_equals_the_same_run_on_repeated_files(tmp_path):
    """The same backward from 06:00, 50 steps: the stream repeats before its first record too.

    Mutant: no pass before the first one -> red."""
    _same(*_pair(tmp_path, range(-3, 2), start=2, n_steps=50, mode={"time_dir": -1.0}))


def test_discrete_run_equals_the_same_run_on_repeated_files(tmp_path):
    """``temporal_interp: false``: Euler, a step of 3 h per ocean record, the wind blended to the
    step start.  Mutant: the pass counted on the record index instead of the clock -> red."""
    _same(*_pair(tmp_path, range(4), start=1, n_steps=20,
                 numerics={"integrator": "euler", "temporal_interp": False, "dt": STEP}))


def test_read_ahead_gives_the_same_tracks(tmp_path):
    """``prefetch_background: 2``: the records read ahead are those of the file.  Mutant: the
    record translated outside the read (in ``get`` alone) -> red."""
    _same(*_pair(tmp_path, range(4), start=1, n_steps=40, numerics={"prefetch_background": 2}))


def test_realizations_start_in_different_passes(tmp_path):
    """Three realizations 10 ocean records (30 h) apart start in three different passes; each
    equals its realization on the written-out files.  Mutant: the passes taken from the first
    realization alone -> red."""
    _pair(tmp_path, range(5), start=1, n_steps=12, time={"num_runs": 3, "run_interval": 10})
    first = _same(tmp_path / "a_r0.nc", tmp_path / "b_r0.nc", "r0 ")
    for k in (1, 2):
        got = _same(tmp_path / f"a_r{k}.nc", tmp_path / f"b_r{k}.nc", f"r{k} ")
        assert not np.array_equal(got["lon"], first["lon"])


# ---------------------------------------------------------------------------
# which records make a pass
# ---------------------------------------------------------------------------

def test_seam_is_interpolated(tmp_path):
    """Uniform 3-hourly wind that blows 2 m/s in the last record (21:00) and 6 m/s in the first
    (00:00), an ocean at rest: the Euler step that starts at 22:30, halfway in the seam, moves
    with 5 % of 4 m/s.

    Mutants: the last record held over the seam -> red (2 m/s); the seam blended with the wrong
    weight -> red."""
    wind = np.zeros((8, 2, LAT.size, LON.size))
    wind[:, 0] = np.array([6.0, 0, 0, 0, 0, 0, 0, 2.0])[:, None, None]
    ocean = _ocean(tmp_path / "o.nc", np.arange(24) * H, speed=0.0)
    entry = _wind(tmp_path / "w.nc", np.arange(8) * STEP, wind)
    _run(_config(tmp_path, ocean, entry, start=22, n_steps=4,
                 numerics={"integrator": "euler", "dt": 0.5 * H}))
    t = _tracks(tmp_path / "out.nc")
    lon, lat = np.radians(t["lon"][0].astype(float)), np.radians(t["lat"][0, 0])
    moved = np.degrees(np.diff(lon)) * 111120.0 * np.cos(lat) / (0.5 * H)
    # the records are the ends of the steps from 22:00, 22:30, 23:00, 23:30
    want = 0.05 * (2.0 + 4.0 * np.array([1.5, 2.0, 2.5]) / 3.0)
    np.testing.assert_allclose(moved, want, rtol=2e-3)


def _spy_reads(monkeypatch):
    """The records of the stream files the run reads, in order."""
    from kelp.readers.cf_latlon import CfLatLonReader
    real, seen = CfLatLonReader.read_stream_record, []

    def read(ds, index, *a, **kw):
        seen.append(int(index))
        return real(ds, index, *a, **kw)

    monkeypatch.setattr(CfLatLonReader, "read_stream_record", staticmethod(read))
    return seen


def test_file_of_a_calendar_year_under_daily_means(tmp_path, monkeypatch):
    """Daily means of the ocean at 12:00 of four days, 3-hourly wind of the same four days from
    00:00 of the first: the period begins at 12:00, where the wind file has no fourth night.  The
    pass begins 12 h earlier, and after the last record (21:00) the wind of the first morning
    follows: the records 28 .. 31, 0 .. 4 in a run from the last 12:00 to the next, and the tracks
    of the written-out files.

    Mutant: the pass begins at the first ocean record always -> red (the stream refused as too
    short)."""
    days, hours = (np.arange(4) + 0.5) * DAY, np.arange(32) * STEP
    kw = dict(n_steps=8, numerics={"integrator": "rk2", "dt": STEP})
    seen = _spy_reads(monkeypatch)
    _run(_config(tmp_path, _ocean(tmp_path / "o1.nc", days, period=4 * DAY),
                 _wind(tmp_path / "w1.nc", hours), start=3, out="a.nc", **kw))
    assert list(dict.fromkeys(seen)) == [28, 29, 30, 31, 0, 1, 2, 3, 4]
    _run(_config(tmp_path, _ocean(tmp_path / "o3.nc", days, period=4 * DAY, passes=range(3)),
                 _wind(tmp_path / "w3.nc", hours, period=4 * DAY, passes=range(3)), start=3,
                 cycle=False, out="b.nc", **kw))
    _same(tmp_path / "a.nc", tmp_path / "b.nc")


def test_longer_stream_uses_only_the_pass(tmp_path):
    """Hourly wind from 5 h before the ocean's day to 16 h after it: the tracks of its cut-out of
    that day, and the attribute names the first and last record used.

    Mutants: the pass begins at the stream's first record -> red; the whole stream taken as the
    pass -> red."""
    seconds, values = (np.arange(-5, 40) + 0.5) * H, _winds(45)
    ocean = _ocean(tmp_path / "o.nc")
    kw = dict(start=1, n_steps=40)
    _run(_config(tmp_path, ocean, _wind(tmp_path / "long.nc", seconds, values), out="a.nc", **kw))
    _run(_config(tmp_path, ocean, _wind(tmp_path / "cut.nc", HOURLY, values[5:29]), out="b.nc",
                 **kw))
    _same(tmp_path / "a.nc", tmp_path / "b.nc")
    want = ("time_averaging: instant; 2005-01-01T00:30:00 .. 2005-01-01T23:30:00; 3600 s; "
            "repeats every 1 day (86400 s)")
    for name in ("a.nc", "b.nc"):
        with xr.open_dataset(tmp_path / name, decode_times=False) as ds:
            assert ds.attrs["aux_stream_atmos_time"] == want


def test_mean_months(tmp_path):
    """Monthly means of 2005 (ocean and wind, ``time_stamp: start``, ``time_window:
    calendar_month``) from 1 November over 120 days, across New Year: the tracks of the same
    months written out for two years.  The period is that of the calendar, 365 days, and the seam
    the 31 days between the middles of December and January.

    Mutant: the period of the stream from its last interval (30.5 days) -> red."""
    edges = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]) * DAY
    kw = dict(start=10, n_steps=240, numerics={"integrator": "rk2", "dt": 0.5 * DAY},
              modules={"stage_probe": {"stream": "atmos", "alpha": 0.0005}})
    for passes, out in ((range(1), "a.nc"), (range(2), "b.nc")):
        ocean = _ocean(tmp_path / f"o_{out}", edges, period=365 * DAY, passes=passes, speed=0.01)
        wind = _wind(tmp_path / f"w_{out}", edges, period=365 * DAY, passes=passes,
                     time_stamp="start", time_window="calendar_month")
        cfg = _config(tmp_path, ocean, wind, cycle=out == "a.nc", out=out, **kw)
        text = cfg.read_text().replace("  time_averaging: instant\n",
                                       "  time_stamp: start\n  time_window: calendar_month\n", 1)
        cfg.write_text(text)
        _run(cfg)
    _same(tmp_path / "a.nc", tmp_path / "b.nc")
    with xr.open_dataset(tmp_path / "a.nc", decode_times=False) as ds:
        assert ds.attrs["aux_stream_atmos_time"].endswith("repeats every 365 days (31536000 s)")


# ---------------------------------------------------------------------------
# refusals and warnings, the same in the run and in kelp info
# ---------------------------------------------------------------------------

def _refused_by_both(cfg, match, capsys):
    _run_refused(cfg, match)
    rc, _out, err = _info(cfg, capsys)
    assert rc == 1
    import re
    assert re.search("error: " + match, err), err
    return err


def test_short_stream_refused(tmp_path, capsys):
    """Twenty hours of hourly wind under an ocean of one day: refused before any output, naming
    both spans and the period.  Mutant: the seam not compared with the interval -> red."""
    cfg = _config(tmp_path, _ocean(tmp_path / "o.nc"), _wind(tmp_path / "w.nc", HOURLY[:20]))
    err = _refused_by_both(cfg, r"data\.aux_streams\.atmos: the stream atmos is shorter than the "
                                r"period", capsys)
    for part in ("1 day (86400 s)", "2005-01-01T00:30:00 .. 2005-01-01T19:30:00",
                 "2005-01-01T00:00:00 .. 2005-01-01T21:00:00", "5 h (18000 s)"):
        assert part in err


def test_other_year_refused(tmp_path, capsys):
    """The wind of the same day one year later repeats with the right period but is another
    year's: refused.  Mutant: the start of the pass not compared with the ocean's -> red."""
    cfg = _config(tmp_path, _ocean(tmp_path / "o.nc"),
                  _wind(tmp_path / "w.nc", HOURLY + 365 * DAY))
    err = _refused_by_both(cfg, r"data\.aux_streams\.atmos: the stream atmos does not hold the "
                                r"period", capsys)
    assert "2006-01-01T00:30:00 .. 2006-01-01T23:30:00" in err


def test_one_record_refused(tmp_path, capsys):
    """A stream of one record has nothing to repeat.  Mutant: the check dropped -> red."""
    cfg = _config(tmp_path, _ocean(tmp_path / "o.nc"), _wind(tmp_path / "w.nc", HOURLY[:1]))
    _refused_by_both(cfg, r"data\.aux_streams\.atmos: the stream atmos has 1 record in the "
                          r"period", capsys)


def test_records_wider_apart_than_the_period_refused(tmp_path, capsys):
    """Records 5 days apart around an ocean of one day: none lies in the period.  Refused with
    the text of the single record.  Mutant: the records of the pass not counted -> red (an error
    of NumPy)."""
    cfg = _config(tmp_path, _ocean(tmp_path / "o.nc"),
                  _wind(tmp_path / "w.nc", np.array([-7.0, -2.0, 3.0, 8.0]) * DAY))
    _refused_by_both(cfg, r"data\.aux_streams\.atmos: the stream atmos has 0 records in the "
                          r"period", capsys)


def test_ocean_of_one_record_refused(tmp_path, capsys):
    """An ocean of one record is steady: it has no period a stream could follow.  Mutant: the
    1 s that stands for its period taken -> red (another text)."""
    cfg = _config(tmp_path, _ocean(tmp_path / "o.nc", np.zeros(1)), _wind(tmp_path / "w.nc", HOURLY),
                  numerics={"integrator": "euler", "temporal_interp": False})
    _refused_by_both(cfg, r"data\.aux_streams\.atmos: the run's own forcing has one record", capsys)


#: 3-hourly records, the last one hour early: a seam of 4 h
LATE = np.array([0.0, 3, 6, 9, 12, 15, 18, 20]) * H


def _scalar_config(tmp, seconds, field):
    from tests.test_aux_streams_time import _cf_stream
    path = _cf_stream(tmp / "s.nc", {"PhyChl": 2}, np.asarray(seconds) / H)
    ocean = _ocean(tmp / "o.nc")
    return _yaml(tmp, *ocean, streams={"ocean": _stream_yaml(path, {"chl": "PhyChl"})},
                 numerics={"integrator": "euler"}, time={"n_steps": 3, "on_exhausted": "cycle"},
                 modules={"stream_probe": {"fields": [{"var": "chl", **field}]}})


def test_long_seam_warns(tmp_path, capsys):
    """Records at most 3 h apart and a seam of 4 h under a threshold of 3 h: one warning, which
    names the two records of the seam; the run goes on.  Mutant: the seam left out of the
    cadence -> red."""
    cfg = _scalar_config(tmp_path, LATE, {"warn": 3 * H})
    text = ("data.aux_streams.ocean: role chl: the interval between the last record 7 "
            "(2005-01-01T20:00:00) and record 0 (2005-01-01T00:00:00) of the next cycle is 4 h "
            "(14400 s), longer than the 10800 s")
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    assert out.count("the interval between") == 1 and text in out
    from kelp.core.config import load_config
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        T.run_tracking(load_config(str(cfg)))
    assert [str(w.message) for w in caught if text in str(w.message)]


def test_long_seam_refused_by_a_limit(tmp_path, capsys):
    """The same seam under a limit of 3 h (light under ``dvm``) is refused.  Mutant: the limit
    not passed to the seam -> red."""
    cfg = _scalar_config(tmp_path, LATE, {"max": 3 * H})
    _refused_by_both(cfg, r"data\.aux_streams\.ocean: role chl: the interval between the last "
                          r"record 7 .* is 4 h \(14400 s\), longer than", capsys)


def test_irregular_means_refused_over_the_pass(tmp_path, capsys):
    """``time_averaging: mean`` with a gap inside the pass that a short run does not reach:
    refused all the same, for the check is over the pass.  Mutant: checked over the records the
    run reads -> red."""
    seconds = np.delete(np.arange(1, 25), 15) * H
    cfg = _config(tmp_path, _ocean(tmp_path / "o.nc"),
                  _wind(tmp_path / "w.nc", seconds, time_averaging="mean"), n_steps=3)
    _refused_by_both(cfg, r"data\.aux_streams\.atmos: time_averaging: mean needs regular record "
                          r"stamps", capsys)


# ---------------------------------------------------------------------------
# resumed runs and the texts
# ---------------------------------------------------------------------------

def test_resume_across_the_seam(tmp_path):
    """A run of 60 h cut after 26 h (in the second pass) and after 47 h, against the run in one
    job: trajectory file with its attributes and restart file bit for bit.  Mutant: the passes
    counted from the start of the leg -> red."""
    from tests import _resume_helpers as rh
    ocean, wind = _ocean(tmp_path / "o.nc"), _wind(tmp_path / "w.nc", HOURLY)
    folders = [tmp_path / "one", tmp_path / "cut"]
    codes = []
    for folder, cuts in zip(folders, ((), (22, 43))):
        folder.mkdir()
        cfg = _config(folder, ocean, wind, start=1, n_steps=60)
        codes.append(rh.jobs(cfg, cuts))
    assert codes == [[0], [75, 75, 0]]
    rh.assert_runs_equal(folders[1], folders[0])


def test_attributes_do_not_depend_on_the_length(tmp_path):
    """The attributes of the stream after 3 steps, after 60 and of a run that starts on another
    record are the same text.  Mutant: the text made from the unrolled axis -> red."""
    ocean, wind = _ocean(tmp_path / "o.nc"), _wind(tmp_path / "w.nc", HOURLY)
    texts = []
    for k, (start, n_steps) in enumerate(((0, 3), (0, 60), (7, 30))):
        _run(_config(tmp_path, ocean, wind, start=start, n_steps=n_steps, out=f"o{k}.nc"))
        with xr.open_dataset(tmp_path / f"o{k}.nc", decode_times=False) as ds:
            texts.append({k: v for k, v in ds.attrs.items() if k.startswith("aux_stream_")})
    assert texts[0] == texts[1] == texts[2]
    assert texts[0]["aux_stream_atmos_time"] == (
        "time_averaging: instant; 2005-01-01T00:30:00 .. 2005-01-01T23:30:00; 3600 s; repeats "
        "every 1 day (86400 s)")


def test_info_names_the_period_and_the_records_used(tmp_path, capsys):
    """The ``clock:`` and ``coverage:`` lines of a stream of 45 records of which 24 are used.
    Mutant: the lines made from the unrolled axis -> red."""
    cfg = _config(tmp_path, _ocean(tmp_path / "o.nc"),
                  _wind(tmp_path / "w.nc", (np.arange(-5, 40) + 0.5) * H), n_steps=60)
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    lines = [line.strip() for line in out.splitlines()]
    assert ("clock:     time_averaging: instant; 24 of 45 records, 2005-01-01T00:30:00 .. "
            "2005-01-01T23:30:00, 3600 s, repeats every 1 day (86400 s)") in lines
    assert ("coverage:  covered: the run samples it at 2005-01-01T00:00:00 .. "
            "2005-01-03T12:00:00; repeats every 1 day (86400 s), the records "
            "2005-01-01T00:30:00 .. 2005-01-01T23:30:00") in lines


@pytest.fixture
def plans_made(monkeypatch):
    made, real = [], st.StreamPlan

    def spy(*args, **kwargs):
        made.append(real(*args, **kwargs))
        return made[-1]

    monkeypatch.setattr(st, "StreamPlan", spy)
    return made


def test_stop_axis_unchanged(tmp_path, capsys, plans_made):
    """Without ``cycle`` the axis is that of the file, and the attribute and the two lines are
    the old texts to the letter.  Mutant: a period also under ``stop`` -> red."""
    seconds = (np.arange(-5, 40) + 0.5) * H
    cfg = _config(tmp_path, _ocean(tmp_path / "o.nc"), _wind(tmp_path / "w.nc", seconds),
                  cycle=False)
    _run(cfg)
    axis = plans_made[0].axis
    assert axis.file_index is None and axis.period is None
    np.testing.assert_array_equal(axis.seconds, seconds)
    with xr.open_dataset(tmp_path / "out.nc", decode_times=False) as ds:
        assert ds.attrs["aux_stream_atmos_time"] == (
            "time_averaging: instant; 2004-12-31T19:30:00 .. 2005-01-02T15:30:00; 3600 s")
    _rc, out, _err = _info(cfg, capsys)
    lines = [line.strip() for line in out.splitlines()]
    assert ("clock:     time_averaging: instant; 45 records, 2004-12-31T19:30:00 .. "
            "2005-01-02T15:30:00, 3600 s") in lines
    assert ("coverage:  covered: the run samples it at 2005-01-01T00:00:00 .. "
            "2005-01-01T10:00:00") in lines


# ---------------------------------------------------------------------------
# streams with rules of their own: sea ice, a first record read before the run
# ---------------------------------------------------------------------------

def test_ice_stream_under_cycle(tmp_path):
    """An iceberg over 10 days in currents, wind and sea ice of 4 days, with and without read-ahead, against the files written out:
    every variable of the store.

    Mutant: the ice records of a step looked up by the record of the file -> red."""
    from tests import _iceberg_case as ic

    def turn(day):
        return 2.0 * np.pi * (np.asarray(day) % 4.0) / 4.0

    def files(folder, passes):
        folder.mkdir()
        days = np.arange(4.0 * passes)
        fine = np.arange(16 * passes) * 0.25
        sea = ic.ocean(folder, "node", days=days,
                       u=lambda d, z, lon, lat: 0.2 + 0.1 * np.sin(turn(d)) + 0.0 * (z + lon),
                       v=lambda d, z, lon, lat: 0.1 * np.cos(turn(d)) + 0.0 * (z + lon))
        entry = ic.ice(folder, sea, days, conc=lambda d, lon, lat: 0.5 + 0.4 * np.sin(turn(d)),
                       u=lambda d, lon, lat: 0.3 * np.cos(turn(d)), v=0.05, volume=0.5)
        return sea, {"atmos": ic.wind(folder, fine, lambda d, lon, lat: 8.0 * np.sin(turn(d)),
                                      3.0), "ice": entry}

    seeds = [ic.row(-50.0, -65.0, 300.0, 200.0, 100.0)]
    runs = {}
    for name, passes, cycle, ahead in (("cycle", 1, "cycle", 0), ("ahead", 1, "cycle", 2),
                                       ("written", 4, "stop", 0)):
        folder = tmp_path / name
        sea, streams = files(folder, passes)
        cfg = ic.berg_config(folder, sea, seeds, streams, dt=6 * H, n_steps=40,
                             time={"start_time_idx": 1, "on_exhausted": cycle},
                             numerics={"prefetch_background": ahead})
        runs[name] = ic.run(cfg)
    assert np.ptp(runs["written"]["lon"]) > 0.05
    for name in ("cycle", "ahead"):
        for key in set(runs["written"]) - {"log", "warnings"}:
            assert_bitwise(runs[name][key], runs["written"][key], f"{name}: {key}")


def test_units_of_the_ice_do_not_depend_on_the_length(tmp_path):
    """The attribute with the units of the ice names the record they were found in: the same after
    one step from the third day and after 20 from the second.  Mutant: the units sought in the
    records the run reads -> red."""
    from tests import _iceberg_case as ic
    days = np.arange(4.0)
    sea = ic.ocean(tmp_path, "node", days=days, u=0.1)
    streams = {"atmos": ic.wind(tmp_path, np.arange(16) * 0.25, 5.0),
               "ice": ic.ice(tmp_path, sea, days, conc=0.5)}
    texts = []
    for start, n_steps in ((2, 1), (1, 20)):
        cfg = ic.berg_config(tmp_path, sea, [ic.row(-50.0, -65.0, 300.0, 200.0, 100.0)], streams,
                             dt=6 * H, n_steps=n_steps, output=f"out{start}.nc",
                             time={"start_time_idx": start, "on_exhausted": "cycle"})
        path, _log, _warned = ic.launch(cfg)
        texts.append({k: v for k, v in ic.attrs(path).items()
                      if k.startswith(("ice_conc_units", "aux_stream_"))})
    assert "ice_conc_units_decision" in texts[0]
    assert texts[0] == texts[1]


def test_first_record_of_a_healpix_stream(tmp_path):
    """A 3-D HEALPix run reads the first record of a full-depth stream before any output: under
    ``cycle`` a record of the file.  Mutant: the entry of the unrolled axis read -> red."""
    pytest.importorskip("healpy")
    from tests import test_healpix_vertical_axes as hv
    from tests.test_aux_streams_time import _quiet_run, _with
    store = hv._vstore(tmp_path / "p.nc", pad=False)
    good = hv._vstore(tmp_path / "s.nc", pad=True, layer_dim="level_s")
    cfg = _with(hv._cfg(tmp_path, store, "good", sample=()),
                {"ocean": _stream_yaml(good, {"chl": "avg_thetao"}, reader="healpix")},
                {"stream_probe": {}})
    cfg.time.on_exhausted = "cycle"
    _quiet_run(cfg)
    assert Path(cfg.data.output_path).exists()
