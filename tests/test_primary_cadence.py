"""The limit a module sets on the record interval of a scalar of the run's own output.

``FieldRequirement(stream="primary", role="passive_step", source_var=..., max_interval_s=...,
warn_interval_s=...)`` is checked before any output on the source stamps, over the records
each realization reads, by the rule of the auxiliary streams (60 s of tolerance).  The runs
are configured runs on synthetic files; the module is ``tests/_primary_probe.PrimaryProbe``
with the role ``algae`` on the variable ``DiaC`` and a limit of five days.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.engine import registry
from tests import _primary_probe as pp
from tests._info_refusal import info_error
from tests._interval_warning import interval_warnings, long_interval
from tests._sea_ice_synth import write_fesom2_single
from tests.test_primary_passive import _edit, _fesom2, _healpix, _info, _patch, _run

DAY = 86400.0
EPOCH = "days since 2001-01-01 00:00:00"
MONTH_STARTS = [0.0, 31.0, 59.0, 90.0, 120.0]


@pytest.fixture(autouse=True)
def _probes(monkeypatch):
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(pp.PrimaryProbe)
    registry.register_module(pp.PrimaryProbeTwo)
    pp.SEEN.clear()


def _stamped(path: Path, names, stamps, units=EPOCH) -> Path:
    """A FESOM2 node file of ``names`` whose records carry ``stamps`` in ``units`` (None: an
    axis without units); an integer ``stamps`` array stays integer."""
    values = {"u": 0.05, "v": 0.0}
    write_fesom2_single(path, {n: values.get(n, 1.0) for n in names}, n_nodes=_patch().n_nodes,
                        n_records=len(stamps))
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
    attrs = {} if units is None else {"units": units}
    if units is not None and " since " in units:
        attrs["calendar"] = "standard"
    ds = ds.assign_coords(time=("time", np.asarray(stamps), attrs))
    path.unlink()
    ds.to_netcdf(path)
    return path


def _case(tmp, stamps, *, units=EPOCH, limit=5 * DAY, data=None, n_steps=12, probe=None,
          **sections) -> Path:
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    if data is None:
        data = _stamped(tmp / "data.nc", ("u", "v", "DiaC"), stamps, units)
    module = {"role": "algae", "source_var": "DiaC", "max_interval_s": limit, **(probe or {})}
    numerics = {"integrator": "euler", **sections.pop("numerics", {})}
    return _fesom2(tmp, data=data, n_steps=n_steps, modules={"primary_probe": module},
                   numerics=numerics, **sections)


def _refusal(cfg) -> str:
    """The run's refusal, before any output, and the same text from ``kelp info``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as exc:
            _run(cfg)
        assert info_error(cfg) == f"{exc.value}"
    assert not list(Path(cfg).parent.glob("out*"))
    return str(exc.value)


def _accepted(cfg):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traj = _run(cfg)
    np.testing.assert_allclose(traj["pp_value"][:, -1], 1.0, rtol=1e-12)
    return traj


HEAD = "modules.primary_probe: data.ncinput: role algae: the interval between "
TAIL = "longer than the module's limit of 432000 s; give the records at the module's cadence"


# ---------------------------------------------------------------------------
# the rule on a run's records
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("step", [DAY, 5 * DAY, 5 * DAY + 60.0], ids=["1d", "5d", "5d60s"])
def test_cadence_accepts(tmp_path, step):
    """Daily and five-day records, and 60 s more, pass a limit of five days."""
    _accepted(_case(tmp_path, np.arange(16) * step / DAY))


def test_cadence_refuses_beyond_the_tolerance(tmp_path):
    """Five days and 61 s: refused naming the interval, both records with their stamps and the
    file's key; ``kelp info`` gives the same text.  Mutant: the check not called in the run, or
    not in ``kelp info`` -> red."""
    text = _refusal(_case(tmp_path, np.arange(16) * (5 * DAY + 61.0), units=EPOCH.replace(
        "days", "seconds")))
    assert text == (f"{HEAD}records 0 and 1 (2001-01-01T00:00:00 .. 2001-01-06T00:01:01) is "
                    f"432061 s, {TAIL}")


def test_cadence_monthly_and_the_limit(tmp_path):
    """Monthly records: refused at five days, accepted at 31 days; the module that sets no
    limit runs, and imports nothing of the check."""
    assert "records 0 and 1 (2001-01-01T00:00:00 .. 2001-02-01T00:00:00) is 31 days (2678400 s)" \
        in _refusal(_case(tmp_path / "a", MONTH_STARTS))
    _accepted(_case(tmp_path / "b", MONTH_STARTS, limit=31 * DAY))
    cfg = _case(tmp_path / "c", MONTH_STARTS)
    _accepted(_edit(cfg, modules={"primary_probe": {"role": "algae", "source_var": "DiaC"}}))


def test_cadence_one_record(tmp_path):
    """One record has no interval; the text names the variable's file, no stream.
    Mutant: ``where`` not applied to the one-record text -> red."""
    text = _refusal(_case(tmp_path, [0.0], n_steps=1, numerics={"temporal_interp": False}))
    assert text == ("modules.primary_probe: data.ncinput: the record interval of algae cannot be "
                    "established: it has one record")


def test_cadence_only_the_records_read(tmp_path):
    """A long interval the run does not reach is no refusal; a later realization that reaches
    it is refused by its number; a backward run checks the records it reads.
    Mutants: the whole axis checked -> red; the first realization alone -> red."""
    stamps = [0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 35.0]
    _accepted(_case(tmp_path / "a", stamps, n_steps=12))
    cfg = _case(tmp_path / "b", stamps, n_steps=12, time={"num_runs": 2, "run_interval": 3})
    text = _refusal(cfg)
    assert text.startswith("modules.primary_probe: realization 1: data.ncinput: role algae: the "
                           "interval between records 4 and 5 "), text
    back = {"mode": {"time_dir": -1.0}}
    _accepted(_case(tmp_path / "c", stamps, n_steps=8, time={"start_time_idx": 3}, **back))
    assert "between records 4 and 5" in _refusal(
        _case(tmp_path / "d", stamps, n_steps=8, time={"start_time_idx": 6}, **back))


def test_cadence_warning(tmp_path):
    """``warn_interval_s`` alone: the run warns and goes on, ``kelp info`` prints the line.
    Mutant: the returned texts dropped -> red."""
    cfg = _case(tmp_path, np.arange(16) * 1.0, probe={"max_interval_s": 5 * DAY,
                                                      "warn_interval_s": 3600.0})
    want = ("modules.primary_probe: data.ncinput: role algae: the interval between records 0 and "
            "1 (2001-01-01T00:00:00 .. 2001-01-02T00:00:00) is 1 day (86400 s), longer than the "
            "3600 s the module's sources resolve")
    with pytest.warns(RuntimeWarning) as rec:
        _run(cfg)
    assert [str(w.message) for w in rec].count(want) == 1
    assert _info(cfg).splitlines().count(f"  warning: {want}") == 1


# ---------------------------------------------------------------------------
# the stamps
# ---------------------------------------------------------------------------

def test_cadence_on_source_stamps(tmp_path):
    """Under ``time_averaging: mean`` the source stamps are checked, not the midpoints: a
    missing record of a five-day series is one ten-day interval (the midpoints would give 7.5
    days twice).  The record-time options move no stamp of the check.
    Mutant: the run's shifted times -> red (the interval)."""
    gap = [0.0, 5.0, 10.0, 20.0, 25.0, 30.0]
    text = _refusal(_mean(_case(tmp_path / "a", gap, n_steps=20)))
    assert "records 2 and 3 (2001-01-11T00:00:00 .. 2001-01-21T00:00:00) is 10 days" in text
    cfg = _case(tmp_path / "b", np.arange(1, 8) * 5.0)
    _accepted(_edit(cfg, data={"time_averaging": None, "time_stamp": "end",
                               "time_window": "5 d"}))


def _mean(cfg) -> Path:
    return _edit(cfg, data={"time_averaging": "mean"})


def test_cadence_mean_looks_one_record_back(tmp_path):
    """The midpoint of a record is formed from its stamp and the one before, so that interval
    is read too: a start behind a long interval is refused under ``mean`` and accepted with
    the records at their stamps.  Mutant: the look-back dropped -> red."""
    stamps = [0.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    cfg = _case(tmp_path / "a", stamps, n_steps=5, time={"start_time_idx": 1})
    _accepted(cfg)
    assert "records 0 and 1 " in _refusal(
        _mean(_case(tmp_path / "b", stamps, n_steps=5, time={"start_time_idx": 1})))


def test_cadence_without_epoch(tmp_path):
    """An axis in seconds without an epoch: the unshifted record times are differenced.
    Mutant: the run's midpoints (4, 5, 5 days) -> accepted -> red."""
    cfg = _mean(_case(tmp_path, np.array([0.0, 4.0, 10.0, 14.0]) * DAY, units="seconds",
                      n_steps=10))
    text = _refusal(cfg)
    assert text == f"{HEAD}records 1 and 2 (345600 s .. 864000 s) is 6 days (518400 s), {TAIL}"


def test_cadence_without_record_times(tmp_path):
    """A plain record index is no record time: refused, unless ``numerics.file_dt`` spaces the
    records.  Mutant: the index read as seconds -> accepted -> red."""
    cfg = _case(tmp_path, np.arange(16, dtype=np.int64), units=None,
                numerics={"temporal_interp": False})
    assert _refusal(cfg) == (
        "modules.primary_probe: the record interval of DiaC cannot be established: the time axis "
        "holds no record times; valid: a time coordinate, or numerics.file_dt")
    _accepted(_edit(cfg, numerics={"file_dt": DAY}))
    six = _edit(cfg, numerics={"file_dt": 6 * DAY, "dt": 6 * DAY})
    assert "is 6 days (518400 s)" in _refusal_of_run(six)


def _refusal_of_run(cfg) -> str:
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    return str(exc.value)


# ---------------------------------------------------------------------------
# on_exhausted: cycle
# ---------------------------------------------------------------------------

def _two_months(tmp, n_steps) -> Path:
    """The means of February and March 2001, each stamped at the start of its month."""
    cfg = _case(tmp, [31.0, 59.0], limit=30 * DAY, n_steps=n_steps,
                time={"on_exhausted": "cycle"})
    return _edit(cfg, data={"time_averaging": None, "time_stamp": "start",
                            "time_window": "calendar_month"})


def test_cadence_cycle_seam(tmp_path):
    """The forcing of the two months repeats after 59 days, so the last record is 31 days from
    the first of the next pass: refused at 30 days when the run wraps, accepted when it does
    not.  Mutants: no seam -> red; the seam on the window centres (29.5 days) -> red; the seam
    checked without a wrap -> red."""
    text = _refusal(_two_months(tmp_path / "a", 70))
    assert text == ("modules.primary_probe: data.ncinput: role algae: the interval between the "
                    "last record 1 (2001-03-01T00:00:00) and record 0 (2001-02-01T00:00:00) of "
                    "the next cycle is 31 days (2678400 s), longer than the module's limit of "
                    "2.592e+06 s; give the records at the module's cadence")
    _accepted(_two_months(tmp_path / "b", 20))


def test_cadence_cycle_start_past_the_end(tmp_path):
    """A backward run whose second realization starts one record past the end of the axis reads
    back across the seam although its last time lies inside.
    Mutant: the end of the realization alone decides -> red."""
    cfg = _two_months(tmp_path, 10)
    _accepted(_edit(cfg, "one.yaml", mode={"time_dir": -1.0}, time={"start_time_idx": 1}))
    for old in tmp_path.glob("out*"):
        old.unlink()
    text = _refusal(_edit(cfg, "two.yaml", mode={"time_dir": -1.0},
                          time={"start_time_idx": 1, "num_runs": 2, "run_interval": 1}))
    assert text.startswith("modules.primary_probe: realization 1: data.ncinput: role algae: the "
                           "interval between the last record 1 "), text


def test_cadence_cycle_checks_the_whole_axis(tmp_path):
    """A run that wraps reads every record: a long interval before its start record is
    refused.  Mutant: the records up to the end of the axis alone -> red."""
    stamps = [0.0, 10.0, 15.0, 20.0, 25.0]
    kw = dict(limit=5 * DAY)
    cfg = _case(tmp_path / "a", stamps, n_steps=9, **kw,
                time={"on_exhausted": "cycle", "start_time_idx": 2})
    _accepted(cfg)
    assert "records 0 and 1 " in _refusal(_case(
        tmp_path / "b", stamps, n_steps=16, **kw,
        time={"on_exhausted": "cycle", "start_time_idx": 2}))


def test_wrapped_rule():
    """Whether a realization passes the end of the axis.  In discrete mode the record index
    decides, in interpolation mode the last time.  Mutant: the last time in both modes -> red
    on the first row (records at 0, 10, 14, 18 days, hourly steps: the time stays inside)."""
    from kelp.engine import primary_cadence as pc
    times = np.array([0.0, 10.0, 14.0, 18.0]) * DAY
    snap = 0.864

    def wrapped(**kw):
        base = dict(temporal_interp=False, idx0=0, n_steps=3, direction=1, n_time=4,
                    t_last=14 * DAY, file_times=times, snap=snap)
        return pc._wrapped(**{**base, **kw})

    assert wrapped(idx0=2, n_steps=4, t_last=14 * DAY + 4 * 3600.0)
    assert not wrapped()
    assert wrapped(idx0=2, direction=-1) and not wrapped(idx0=3, direction=-1)
    interp = dict(temporal_interp=True, n_steps=400)
    assert wrapped(**interp, t_last=times[-1] + 2 * snap)
    assert not wrapped(**interp, t_last=times[-1] + snap / 2)
    assert wrapped(**interp, direction=-1, t_last=-2 * snap)
    assert not wrapped(**interp, direction=-1, t_last=-snap / 2)


# ---------------------------------------------------------------------------
# the sources
# ---------------------------------------------------------------------------

def test_cadence_broad_glob_directory(tmp_path):
    """A FESOM2 folder without the yearly layout: the stamps come from its files.
    Mutant: the folder itself opened -> red."""
    for name, step in (("six", 6.0), ("five", 5.0)):
        folder = tmp_path / name / "data"
        folder.mkdir(parents=True)
        stamps = np.arange(6) * step
        for var in ("u", "v", "w", "ssh", "temp", "salt", "DiaC"):
            _stamped(folder / f"{var}.nc", (var,), stamps)
        cfg = _case(tmp_path / name, None, data=folder)
        if name == "six":
            assert _refusal(cfg) == (
                f"{HEAD}records 0 and 1 (2001-01-01T00:00:00 .. 2001-01-07T00:00:00) is 6 days "
                f"(518400 s), {TAIL}")
        else:
            _accepted(cfg)


def test_cadence_broad_glob_reads_the_velocity_records(tmp_path):
    """In such a folder the reader keeps the records of the ``u`` file: a scalar with more
    records of its own is read at those only, so their interval counts.
    Mutant: the scalar's own file -> daily -> accepted -> red."""
    folder = tmp_path / "data"
    folder.mkdir()
    for var in ("u", "v"):
        _stamped(folder / f"{var}.nc", (var,), np.arange(6) * 6.0)
    _stamped(folder / "DiaC.nc", ("DiaC",), np.arange(31) * 1.0)
    text = _refusal(_case(tmp_path, None, data=folder))
    assert "records 0 and 1 (2001-01-01T00:00:00 .. 2001-01-07T00:00:00) is 6 days" in text


def test_cadence_yearly_files(tmp_path):
    """The yearly layout: the records run on across the files, so the interval from the last
    record of a year to the first of the next is checked.
    Mutant: the first file alone -> red."""
    folder = tmp_path / "data"
    folder.mkdir()
    for var in ("u", "v", "DiaC"):
        _stamped(folder / f"{var}.fesom.2001.nc", (var,), [350.0, 355.0, 360.0])
        _stamped(folder / f"{var}.fesom.2002.nc", (var,), [370.0, 375.0, 380.0])
    text = _refusal(_case(tmp_path, None, data=folder, n_steps=20))
    assert "records 2 and 3 (2001-12-27T00:00:00 .. 2002-01-06T00:00:00) is 10 days" in text


@pytest.mark.parametrize("separate", [False, True], ids=["main", "scalars"])
def test_cadence_healpix_source(tmp_path, separate):
    """A HEALPix run names the store the variable comes from.  Mutant: always
    ``data.ncinput`` -> red."""
    pytest.importorskip("healpy")
    cfg = _healpix(tmp_path, separate=separate, modules={"primary_probe": {
        "max_interval_s": 3600.0}})
    key = "data.ncinput_scalars" if separate else "data.ncinput"
    assert _refusal(cfg).startswith(
        f"modules.primary_probe: {key}: role temp: the interval between records 0 and 1 "
        "(2005-01-01T23:15:00 .. 2005-01-02T23:15:00) is 1 day (86400 s), ")


def test_cadence_fesom14(tmp_path, monkeypatch):
    """FESOM 1.4 monthly means with time bounds: the resolved window centres are checked, and
    the text carries their dates.  Mutant: labels in seconds -> red."""
    pytest.importorskip("cftime")
    from tests import test_fesom14_tracking as f14
    edges = np.array([0.0, 31.0, 60.0, 91.0, 121.0, 152.0, 182.0])    # 2000 is a leap year

    def monthly(n_time, bounds):
        b = np.stack([edges[:n_time], edges[1:n_time + 1]], axis=1)
        return ([("time", ("time",), b.mean(axis=1),
                  {"units": "days since 2000-01-01", "calendar": "proleptic_gregorian",
                   "standard_name": "time", "bounds": "time_bnds"}),
                 ("time_bnds", ("time", "bnds"), b, {})], {"bnds": 2})

    monkeypatch.setattr(f14, "_time_vars", monthly)
    data = f14._data(tmp_path / "data", {**f14.FIELDS, "thetao": f14._u})
    cfg = f14._cfg(tmp_path, data=data, n_steps=3)
    cfg.time.start_date = "2000-01-20T12:00"
    cfg.numerics.integrator = "euler"
    limits = {"role": "algae", "source_var": "thetao", "max_interval_s": 5 * DAY}
    cfg.modules = {"primary_probe": limits}
    text = _refusal_of_run(cfg)
    assert text == (f"{HEAD}records 0 and 1 (2000-01-16T12:00:00 .. 2000-02-15T12:00:00) is 30 "
                    f"days (2592000 s), {TAIL}")
    cfg.modules = {"primary_probe": {**limits, "max_interval_s": 31 * DAY}}
    _run(cfg)


@pytest.mark.parametrize("form", ["path", "glob", "list"])
def test_cadence_nemo_sources(tmp_path, form):
    """A NEMO run takes its records from the grid_T files (one path, a glob or a list), whose
    time dimension has the model's own name.  Mutant: ``data.ncinput`` opened as one file with
    a dimension ``time`` -> red."""
    from types import SimpleNamespace

    from kelp.engine import primary_cadence as pc
    from kelp.readers import get_reader
    from tests.test_nemo_reader import _make_nemo
    path, _mask = _make_nemo(tmp_path)
    spec = {"path": path, "glob": str(tmp_path / "EXP_grid_T*.nc"), "list": [path]}[form]
    ds = get_reader("nemo").open_dataset(path)
    config = SimpleNamespace(data=SimpleNamespace(ncinput=spec),
                             numerics=SimpleNamespace(file_dt=None))
    axis = pc.primary_axis(config, "nemo", ds, "thetao", None)
    np.testing.assert_array_equal(axis.seconds, np.arange(4) * 3600.0)
    assert axis.labels[1] == "2020-01-01T01:00:00" and axis.where == "data.ncinput"


@pytest.mark.parametrize("model", ["nemo", "xmitgcm", "gluemncbig"])
def test_the_cadence_check_opens_the_right_file(tmp_path, model):
    """Records five days apart, the nutrient in two files of its own, the later one with another
    epoch: the interval is read from these files, and the text names their key.  Mutant: the
    files of ``data.ncinput`` -> red."""
    from kelp.readers import get_reader
    from kelp.core.config import load_config
    from tests.test_scalar_files_cgrid import Case
    case = Case(tmp_path / "run", model)
    name = case.scalars[1]
    case.every(5)
    case.full[name].attrs["units"] = "mmol m-3"
    case.write("n_1.nc", [name], slice(0, 1))
    case.write("n_2.nc", [name], slice(1, None), epoch="2019-12-25")

    def config(limit):
        return case.config(f"d{limit}", scalars="n_*.nc", mode={"sample_vars": []}, modules={
            "regulated_sinking": {"tau": 5.0, "w_min": 0.0, "w_max": 1.0, "din_var": name,
                                  "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive",
                                  "max_bgc_interval_s": limit * DAY}})

    kind = "nemo" if model == "nemo" else "mitgcm"
    files = get_reader(kind).variable_files(load_config(str(config(4))), name)
    assert [Path(f).name for f, _ in files] == ["n_1.nc", "n_2.nc"]
    main = get_reader(kind).variable_files(load_config(str(config(4))), "uo" if model == "nemo"
                                           else case.u)
    assert [Path(f).name for f, _ in main] == [case.files["main"]]
    texts = interval_warnings(config(4))
    (text,) = [t for t in texts if "role din:" in t]
    assert "data.ncinput_scalars: role din: the interval between records 0 and 1 (2020-01-01T" in text
    assert "2020-01-06T" in text and "is 5 days (432000 s)" in text
    assert text.endswith(long_interval("regulated_sinking", "max_bgc_interval_s", 345600))
    assert interval_warnings(config(5)) == []


def test_one_warning_for_the_roles_of_one_interval():
    """Texts that differ in the role, or in the records of another realization, become one with the
    records of the first; another length or source stays, in the order given.  Mutants: the length
    left out of the comparison -> red; the records in it -> red."""
    from kelp.engine.streams import merge_roles
    text = "modules.m: data.{}: role {}: the interval between records {} and 9 (a .. b) is {} days"
    assert merge_roles([text.format("ncinput", "u", 0, 5), "another", text.format("ncinput", "t", 0, 5),
                        text.format("ncinput", "u", 4, 5), text.format("ncinput", "s", 0, 6),
                        text.format("ncinput_w", "t", 0, 5)]) == [
        text.format("ncinput", "u, t", 0, 5).replace("role ", "roles "), "another",
        text.format("ncinput", "s", 0, 6), text.format("ncinput_w", "t", 0, 5)]


# ---------------------------------------------------------------------------
# kelp info, the resolution, the texts of check_cadence
# ---------------------------------------------------------------------------

def test_cadence_info_without_a_step_count(tmp_path):
    """Without a step count ``kelp info`` cannot know the records: one line says so, and
    nothing is refused.  Mutant: the line dropped -> red."""
    cfg = _edit(_case(tmp_path, MONTH_STARTS), time={"n_steps": None})
    line = ("  the record interval of DiaC: not checked (kelp info needs numerics.dt and the "
            "step count)")
    assert _info(cfg).splitlines().count(line) == 1


def test_resolved_cadence():
    """The limits by module in run order; a field without any is not listed, so a run without
    limits has an empty tuple."""
    from tests.test_primary_passive import _facts
    facts = _facts(aux_streams=())
    got = registry.resolve_modules(
        {"primary_probe": {"role": "algae", "source_var": "DiaC", "max_interval_s": 5.0},
         "primary_probe_two": {"warn_interval_s": 7.0}}, facts)
    assert got.primary_cadence == (("primary_probe", "algae", "DiaC", 5.0, None),
                                   ("primary_probe_two", "temp", "temp", None, 7.0))
    assert registry.resolve_modules({"primary_probe": {}}, facts).primary_cadence == ()


def test_check_cadence_where():
    """``where`` takes the place of the stream in the texts, with and without a module's key.
    Mutant: ``the stream records`` kept -> red."""
    from kelp.engine.streams import check_cadence
    args = (np.array([0.0, 7200.0]), ("a", "b"), np.arange(2))
    kw = dict(warn_interval_s=None, name="data.ncinput", role="algae", n_records=2,
              where="data.ncinput", max_interval_s=3600.0)
    head = ("data.ncinput: role algae: the interval between records 0 and 1 (a .. b) is 2 h "
            "(7200 s), longer than the ")
    with pytest.raises(ValueError) as exc:
        check_cadence(*args, **kw)
    assert str(exc.value) == (head + "module's limit of 3600 s; give the records at the "
                              "module's cadence")
    with pytest.raises(ValueError) as exc:
        check_cadence(*args, **kw, module="m", key="k")
    assert str(exc.value) == (head + "limit of 3600 s of modules.m; give the records at the "
                              "module's cadence, or raise modules.m.k")
