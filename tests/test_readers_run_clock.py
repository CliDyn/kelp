"""The run clock start as ``kelp info`` resolves it, without the tracking loop.

``kelp info`` must not import :mod:`kelp.tracking`, so the start-date helpers
(``_iso_components``, ``_shift_to_midpoints``, ``_resolve_start_date``) live in
:mod:`kelp.readers`, next to ``default_time_averaging``.  Pinned here:

* the helpers give what the tracking module's names give (exact values);
* ``run_clock_start`` resolves ``(file_times, start_idx, sim_time_start,
  n_steps)`` as ``run_tracking`` hands them to ``run_single_realization``:
  every case is compared with a configured run whose realization entry is
  intercepted (the midpoint shift, the record-time options, an axis without
  a calendar and ``numerics.file_dt``, an interpolated ``start_date``, the
  backward ``end_time_idx`` rule, an invalid ``data.time_averaging``);
* ``info_release_offsets`` resolves ``time.release_dates`` against that start.

All data are synthetic, written to ``tmp_path``.
"""
import dataclasses
import warnings

import numpy as np
import pytest
import xarray as xr

from kelp import readers, tracking
from kelp.readers import _open_run_dataset, get_reader
from tests._stats_synth import case_2d_config


def _hourly_ds(n_time=6):
    """Hourly datetime64 stamps from 2001-01-31T00:00 (proleptic Gregorian)."""
    t0 = np.datetime64("2001-01-31T00:00", "s")
    times = t0 + (np.arange(n_time) * 3600).astype("timedelta64[s]")
    return xr.Dataset({"u": (("time", "elem"), np.zeros((n_time, 3)))},
                      coords={"time": times})


# ---------------------------------------------------------------------------
# the helpers moved from the tracking module
# ---------------------------------------------------------------------------

def test_moved_helpers_identical():
    """The helpers in ``readers`` give the tracking module's results.

    Red on the source without them: ``AttributeError`` (module
    ``kelp.readers`` has no attribute ``_shift_to_midpoints``)."""
    out = readers._shift_to_midpoints(np.array([0.0, 10.0, 30.0]))
    np.testing.assert_array_equal(out, [-5.0, 5.0, 20.0])
    np.testing.assert_array_equal(
        tracking._shift_to_midpoints(np.array([0.0, 10.0, 30.0])), out)
    np.testing.assert_array_equal(readers._shift_to_midpoints(np.array([7.0])), [7.0])

    msg = ("start_date 'x' is not an ISO date "
           "(YYYY-MM-DD[THH[:MM[:SS[.ffffff]]]]).")
    with pytest.raises(ValueError) as got:
        readers._iso_components("x")
    assert str(got.value) == msg
    with pytest.raises(ValueError) as ref:
        tracking._iso_components("x")
    assert str(ref.value) == msg
    assert readers._iso_components("2001-01-31 06:30:15.5") == (
        2001, 1, 31, 6, 30, 15, 500000)

    ds = _hourly_ds()
    ft, _ = readers.extract_time_info(ds)
    cases = [("2001-01-31T02:00", False, (2, 7200.0)),
             ("2001-01-31T02:00", True, (2, 7200.0)),
             ("2001-01-31T02:30", True, (2, 9000.0))]
    for date, interp, expected in cases:
        got = readers._resolve_start_date(ds, date, ft, interp)
        assert (int(got[0]), float(got[1])) == expected, (date, interp)
        ref = tracking._resolve_start_date(ds, date, ft, interp)
        assert (int(got[0]), float(got[1])) == (int(ref[0]), float(ref[1]))
    with pytest.raises(ValueError, match="does not match any file timestep"):
        readers._resolve_start_date(ds, "2001-01-31T02:30", ft, False)


def test_default_time_averaging():
    """The default of an unset ``data.time_averaging`` per mesh type: means
    for FESOM2 and HEALPix, snapshots for every other reader.

    Mutant: dropping the ``healpix`` branch turns the second assertion red."""
    assert readers.default_time_averaging("fesom2") == "mean"
    assert readers.default_time_averaging("healpix") == "mean"
    assert readers.default_time_averaging("FESOM2") == "mean"
    assert readers.default_time_averaging("nemo") == "instant"
    assert readers.default_time_averaging("fesomc") == "instant"
    assert readers.default_time_averaging("fesom14") == "instant"


# ---------------------------------------------------------------------------
# run_clock_start against run_tracking
# ---------------------------------------------------------------------------

class _Entered(Exception):
    """Raised by the intercepted realization entry, carrying its keywords."""

    def __init__(self, kwargs):
        super().__init__("intercepted")
        self.kwargs = kwargs


def _run_clock(config, monkeypatch):
    """``(file_times, start_idx, sim_time_start, n_steps)`` as ``run_tracking``
    passes them to ``run_single_realization`` (intercepted before any step)."""
    def _intercept(**kwargs):
        raise _Entered(kwargs)

    monkeypatch.setattr(tracking, "run_single_realization", _intercept)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_Entered) as got:
            tracking.run_tracking(dataclasses.replace(config), verbose=False)
    kw = got.value.kwargs
    return kw["file_times"], kw["start_time_idx"], kw["sim_time_start"], kw["n_steps"]


def _info_clock(config):
    """``run_clock_start`` on the dataset as ``kelp info`` opens it."""
    reader = get_reader(config.mesh.type)
    mesh = reader.load_mesh(config.mesh)
    ds = _open_run_dataset(reader, mesh, config)
    return readers.run_clock_start(config, ds, dt=float(config.numerics.dt))


def _same(got, ref):
    ft, idx, sim, n = got
    rft, ridx, rsim, rn = ref
    if rft is None:
        assert ft is None
    else:
        assert ft is not None
        np.testing.assert_array_equal(np.asarray(ft, np.float64),
                                      np.asarray(rft, np.float64))
    assert int(idx) == int(ridx)
    assert (sim is None) == (rsim is None)
    if rsim is not None:
        assert float(sim) == float(rsim)
    assert int(n) == int(rn)


def _cfg(tmp_path, **kw):
    return case_2d_config(tmp_path, output_path="", n_particles=2, **kw)


def test_run_clock_start_cases(tmp_path, monkeypatch):
    """Exact tuples, each equal to what ``run_tracking`` resolves.

    * ``start_time_idx = 2``, discrete: the raw hourly axis, index 2;
    * ``start_date`` between records, interpolated: index 2, 9000 s;
    * ``start_date`` with ``duration_days``: ``n_steps = int(days 86400 / dt)``;
    * ``time_averaging: mean``, discrete: the axis shifted to window centres
      (mutant: no shift is red on the first value, -1800);
    * backward with ``end_time_idx = 5`` and no ``n_steps``: start index 5
      (mutant: dropping the backward rule gives index 0)."""
    hours = np.arange(10, dtype=np.float64) * 3600.0

    cfg = _cfg(tmp_path / "a", n_steps=4, n_time=10, start_time_idx=2,
               temporal_interp=False)
    got = _info_clock(cfg)
    _same(got, (hours, 2, None, 4))
    _same(got, _run_clock(cfg, monkeypatch))

    cfg = _cfg(tmp_path / "b", n_steps=4, n_time=10, start_date="2001-01-31T02:30",
               integrator="euler")
    got = _info_clock(cfg)
    _same(got, (hours, 2, 9000.0, 4))
    _same(got, _run_clock(cfg, monkeypatch))

    cfg = _cfg(tmp_path / "c", n_steps=4, n_time=10, start_date="2001-01-31T01:00",
               duration_days=0.25)
    got = _info_clock(cfg)
    _same(got, (hours, 1, 3600.0, 6))
    _same(got, _run_clock(cfg, monkeypatch))

    cfg = _cfg(tmp_path / "d", n_steps=4, n_time=10, time_averaging="mean",
               temporal_interp=False)
    got = _info_clock(cfg)
    _same(got, (hours - 1800.0, 0, None, 4))
    _same(got, _run_clock(cfg, monkeypatch))

    cfg = _cfg(tmp_path / "e", n_steps=4, n_time=10, time_dir=-1.0,
               temporal_interp=False)
    cfg.time = dataclasses.replace(cfg.time, n_steps=None, end_time_idx=5)
    got = _info_clock(cfg)
    _same(got, (hours, 5, None, 5))
    _same(got, _run_clock(cfg, monkeypatch))


def test_run_clock_start_record_time_options(tmp_path, monkeypatch):
    """With the stamp options the axis is the resolved one, never shifted
    again, though FESOM2's default is ``mean``.

    Mutant: shifting whenever ``data.time_averaging`` is unset (ignoring
    ``_record_time_mode``) gives ``-1800`` as the first value: red."""
    cfg = _cfg(tmp_path, n_steps=4, n_time=10, time_averaging=None,
               time_stamp="end", time_window="1 h", temporal_interp=False)
    got = _info_clock(cfg)
    _same(got, (np.arange(10, dtype=np.float64) * 3600.0, 0, None, 4))
    _same(got, _run_clock(cfg, monkeypatch))


def test_run_clock_start_undecoded_axis_file_dt(tmp_path, monkeypatch):
    """An axis without a calendar (an index ``0 .. N-1``) takes
    ``numerics.file_dt``; the midpoint shift of ``time_averaging: mean``
    applies to decoded axes only, before the axis is synthesised, as in
    ``run_tracking``.

    Mutant: synthesising ``arange * file_dt`` before the shift gives the
    shifted axis (first value -1800): red."""
    cfg = _cfg(tmp_path, n_steps=4, n_time=10, time_averaging="mean",
               temporal_interp=False, file_dt=3600.0)
    path = cfg.data.ncinput
    with xr.open_dataset(path) as src:
        data = src.load()
    data = data.assign_coords(time=("time", np.arange(10, dtype=np.int64)))
    path2 = str(tmp_path / "vel_index.nc")
    data.to_netcdf(path2)
    cfg.data = dataclasses.replace(cfg.data, ncinput=path2)
    got = _info_clock(cfg)
    _same(got, (np.arange(10, dtype=np.float64) * 3600.0, 0, None, 4))
    _same(got, _run_clock(cfg, monkeypatch))

    # without numerics.file_dt the axis stays unknown
    cfg2 = dataclasses.replace(cfg, numerics=dataclasses.replace(cfg.numerics,
                                                                 file_dt=None))
    ft, idx, sim, n = _info_clock(cfg2)
    assert ft is None and idx == 0 and sim is None and n == 4


def test_run_clock_start_refuses_invalid_time_averaging(tmp_path, monkeypatch):
    """An invalid ``data.time_averaging`` (set after the config was built) is
    refused with ``run_tracking``'s message.

    Mutant: no refusal (falling back to the default) returns a tuple: red."""
    cfg = _cfg(tmp_path, n_steps=4, n_time=10)
    cfg.data.time_averaging = "avg"
    msg = "data.time_averaging must be 'mean' or 'instant', got 'avg'"
    with pytest.raises(ValueError) as got:
        _info_clock(cfg)
    assert str(got.value) == msg
    with pytest.raises(ValueError) as ref:
        _run_clock(cfg, monkeypatch)
    assert str(ref.value) == msg


# ---------------------------------------------------------------------------
# info_release_offsets
# ---------------------------------------------------------------------------

def _info_offsets(config):
    reader = get_reader(config.mesh.type)
    mesh = reader.load_mesh(config.mesh)
    ds = _open_run_dataset(reader, mesh, config)
    return readers.info_release_offsets(config, ds, dt=float(config.numerics.dt))


def test_info_release_offsets(tmp_path):
    """``None`` without ``time.release_dates``; the offsets from the run start
    on an hourly proleptic-Gregorian axis with them.

    The interpolated start between records anchors the dates at the start
    instant (mutant: anchoring at the record before it, ``file_times[2]``,
    puts 02:30 off the step grid and raises)."""
    cfg = _cfg(tmp_path / "a", n_steps=8, n_time=10)
    assert _info_offsets(cfg) is None

    cfg = _cfg(tmp_path / "b", n_steps=8, n_time=10,
               release_dates=["2001-01-31T00:00", "2001-01-31T02:00"])
    got = _info_offsets(cfg)
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, [0.0, 7200.0])

    cfg = _cfg(tmp_path / "c", n_steps=6, n_time=10, start_date="2001-01-31T02:30",
               release_dates=["2001-01-31T02:30", "2001-01-31T04:30"])
    np.testing.assert_array_equal(_info_offsets(cfg), [0.0, 7200.0])

    cfg = _cfg(tmp_path / "d", n_steps=8, n_time=10,
               release_dates=["2001-01-31T00:30"])
    with pytest.raises(ValueError, match="not a whole number of steps"):
        _info_offsets(cfg)


def test_info_release_offsets_backward(tmp_path):
    """A backward run orders the dates backward from its start record.

    Mutant: direction +1 refuses the decreasing dates (order): red."""
    cfg = _cfg(tmp_path, n_steps=4, n_time=10, start_time_idx=6, time_dir=-1.0,
               temporal_interp=False,
               release_dates=["2001-01-31T06:00", "2001-01-31T04:00"])
    np.testing.assert_array_equal(_info_offsets(cfg), [0.0, 7200.0])
