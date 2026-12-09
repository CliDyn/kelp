"""``time.release_dates`` in a configured run (synthetic 2-D case only).

The seed set is released at each date: the dates are resolved once, against
the start of global step 0 on the forcing calendar (the record clock
origin), to whole steps of ``numerics.dt``; a date off the step grid, or a
time axis without a calendar epoch, is refused before any output exists.
The run's own record clock agrees with ``release_clock_origin`` fed by
``readers.run_clock_start`` (what ``kelp info`` resolves).
"""
from __future__ import annotations

import dataclasses
import os
import warnings

import numpy as np
import pytest

from tests import _stats_synth as synth


def _nc(path):
    import xarray as xr
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
        return ({k: np.asarray(ds[k].values) for k in ds.variables}, dict(ds.attrs))


def _run(cfg):
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
    return _nc(cfg.data.output_path)


def test_release_dates_run(tmp_path, capsys):
    """Two dates, two seeds: four particles; pulse 0 at 01:00 (step 1), pulse
    1 at 03:00 (step 3).  The global attribute ``release_dates`` joins the
    dates; ``release_time`` (seconds on the axis epoch) is 3600 for pulse 0
    and 10800 for pulse 1; pulse 1 is NOT_RELEASED (4) in the records after
    steps 0..2 and ALIVE from the record after step 3.

    Red on the source without the key: every pulse released at step 0."""
    dates = ["2001-01-31T01:00", "2001-01-31T03:00"]
    cfg = synth.case_2d_config(tmp_path, n_steps=6, n_particles=2, release_dates=dates)
    assert cfg.time.n_pulses == 2
    got, attrs = _run(cfg)
    out = capsys.readouterr().out
    assert attrs["release_dates"] == "2001-01-31T01:00,2001-01-31T03:00"
    assert int(attrs["n_pulses"]) == 2
    assert "max_age_steps" not in attrs
    np.testing.assert_array_equal(got["release_time"], [3600.0, 3600.0, 10800.0, 10800.0])
    st = got["status"]
    assert np.all(st[:2, 0] == 4) and np.all(st[:2, 1:] == 1)
    assert np.all(st[2:, :3] == 4) and np.all(st[2:, 3:] == 1)
    assert np.all(np.isnan(got["lon"][2:, :3]))
    line = [ln for ln in out.splitlines() if ln.startswith("  Release dates:")]
    assert len(line) == 1, out
    assert "step 1" in line[0] and "step 3" in line[0]


def test_release_dates_from_an_interpolated_start(tmp_path):
    """A ``start_date`` between records (02:30, Euler, interpolated): the
    dates count from that instant, so 02:30 and 04:30 are steps 0 and 2 and
    ``release_time`` is 9000 and 16200 s.

    Mutant: the dates anchored at the record before the start (7200 s) put
    02:30 off the step grid and refuse the run: red."""
    dates = ["2001-01-31T02:30", "2001-01-31T04:30"]
    cfg = synth.case_2d_config(tmp_path, n_steps=4, n_particles=2, n_time=10,
                               start_date="2001-01-31T02:30", integrator="euler",
                               release_dates=dates)
    got, _ = _run(cfg)
    np.testing.assert_array_equal(got["release_time"], [9000.0, 9000.0, 16200.0, 16200.0])
    st = got["status"]
    assert np.all(st[:2] == 1)
    assert np.all(st[2:, :2] == 4) and np.all(st[2:, 2:] == 1)


def test_release_dates_with_max_age(tmp_path, capsys):
    """Dates plus a max age: each pulse moves N steps from its own release
    step; the summary prints the max age in days and steps."""
    dates = ["2001-01-31T00:00", "2001-01-31T02:00"]
    cfg = synth.case_2d_config(tmp_path, n_steps=8, n_particles=2, release_dates=dates,
                               max_age_days=3 / 24)
    got, attrs = _run(cfg)
    out = capsys.readouterr().out
    assert "  Max age:           0.125 d = 3 steps" in out
    st = got["status"]
    assert list(st[0]) == [1, 1, 1, 5, 5, 5, 5, 5]
    assert list(st[2]) == [4, 4, 1, 1, 1, 5, 5, 5]
    assert int(attrs["max_age_steps"]) == 3


def test_release_dates_refused_before_output(tmp_path):
    """A date off the step grid is refused with "whole number of steps" and
    no output exists; a numeric time axis without units (``numerics.file_dt``
    gives the record spacing) is refused with "calendar epoch"."""
    cfg = synth.case_2d_config(tmp_path / "a", n_steps=6, n_particles=2,
                               release_dates=["2001-01-31T01:30"])
    with pytest.raises(ValueError, match="whole number of steps"):
        _run(cfg)
    assert not os.path.exists(cfg.data.output_path)

    import xarray as xr
    cfg = synth.case_2d_config(tmp_path / "b", n_steps=6, n_particles=2, file_dt=3600.0,
                               release_dates=["2001-01-31T01:00"])
    path = cfg.data.ncinput
    with xr.open_dataset(path, decode_times=False) as src:
        data = src.load()
    data = data.assign_coords(time=("time", np.arange(data.sizes["time"], dtype=np.int64)))
    path2 = str(tmp_path / "b" / "vel_index.nc")
    data.to_netcdf(path2)
    cfg.data = dataclasses.replace(cfg.data, ncinput=path2)
    with pytest.raises(ValueError, match="calendar epoch"):
        _run(cfg)
    assert not os.path.exists(cfg.data.output_path)


def test_release_dates_attribute_edit_refused(tmp_path):
    """``n_pulses`` changed by hand after the configuration was built no longer
    matches the dates: refused before any output."""
    cfg = synth.case_2d_config(tmp_path, n_steps=6, n_particles=2,
                               release_dates=["2001-01-31T01:00", "2001-01-31T03:00"])
    cfg.time.n_pulses = 3
    with pytest.raises(ValueError, match="release_dates"):
        _run(cfg)
    assert not os.path.exists(cfg.data.output_path)


def test_release_dates_sharded_refused_before_output(tmp_path):
    """Two release dates with a shard-0 header (``# kelp particle_offset 0``)
    or ``data.particle_offset: 0`` are refused through ``run_tracking`` with
    "cannot be sharded" before any output exists.

    Mutant: allowing offset 0 for pulsed releases lets both runs succeed: red."""
    dates = ["2001-01-31T00:00", "2001-01-31T02:00"]
    cfg_hdr = synth.case_2d_config(tmp_path / "hdr", ext=".zarr", n_steps=6,
                                   n_particles=2, release_dates=dates)
    with open(cfg_hdr.data.inicloud, encoding="utf-8") as fh:
        body = fh.read()
    with open(cfg_hdr.data.inicloud, "w", encoding="utf-8") as fh:
        fh.write("# kelp particle_offset 0\n" + body)
    with pytest.raises(ValueError, match="cannot be sharded"):
        _run(cfg_hdr)
    assert not os.path.exists(cfg_hdr.data.output_path)

    cfg_off = synth.case_2d_config(tmp_path / "off", ext=".zarr", n_steps=6,
                                   n_particles=2, release_dates=dates,
                                   particle_offset=0)
    with pytest.raises(ValueError, match="cannot be sharded"):
        _run(cfg_off)
    assert not os.path.exists(cfg_off.data.output_path)


def _info_origin(cfg):
    """``release_clock_origin`` fed by ``readers.run_clock_start`` on the
    dataset as ``kelp info`` opens it."""
    from kelp import readers
    from kelp.core.release import release_clock_origin
    reader = readers.get_reader(cfg.mesh.type)
    mesh = reader.load_mesh(cfg.mesh)
    ds = readers._open_run_dataset(reader, mesh, cfg)
    dt = float(cfg.numerics.dt)
    ft, idx, sim, _n = readers.run_clock_start(cfg, ds, dt=dt)
    return release_clock_origin(temporal_interp=bool(cfg.numerics.temporal_interp),
                                sim_time_start=sim, start_idx=idx, file_times=ft,
                                n_time_total=int(ds.sizes["time"]), dt=dt)


def test_release_clock_origin_agrees_with_the_run(tmp_path):
    """Four configurations: an interpolated ``start_date`` between records,
    discrete ``start_time_idx = 2``, discrete ``time_averaging: mean`` and a
    backward legacy run with ``end_time_idx``.  The origin from
    ``run_clock_start`` equals the run's T_g0, read from the output as
    ``time[0] - dt * direction``, exactly."""
    cases = {
        "interp": dict(start_date="2001-01-31T02:30", integrator="euler", n_steps=4),
        "discrete": dict(start_time_idx=2, temporal_interp=False, n_steps=4),
        "mean": dict(time_averaging="mean", temporal_interp=False, n_steps=4),
        "backward": dict(time_dir=-1.0, temporal_interp=False, n_steps=4),
    }
    expect = {"interp": 9000.0, "discrete": 7200.0, "mean": -1800.0, "backward": 18000.0}
    for name, kw in cases.items():
        cfg = synth.case_2d_config(tmp_path / name, n_particles=2, n_time=10, **kw)
        if name == "backward":
            cfg.time = dataclasses.replace(cfg.time, n_steps=None, end_time_idx=5)
        origin = _info_origin(cfg)
        got, _ = _run(cfg)
        direction = 1 if cfg.mode.time_dir >= 0 else -1
        t_g0 = float(got["time"][0]) - float(cfg.numerics.dt) * direction
        assert origin == t_g0, name
        assert origin == expect[name], name
