"""Unit tests for release dates, clock origin, ISO date parsing and TimeConfig keys."""
from __future__ import annotations

import dataclasses
import datetime
import textwrap
import warnings

import numpy as np
import pytest

from kelp.core.config import TimeConfig, load_config
from kelp.core.particles import ParticleStatus
from kelp.core.release import (
    build_release_state,
    parse_iso_date,
    release_clock_origin,
    release_date_offsets,
    release_schedule_rows,
    resolve_particle_offset,
)


EPOCH_GREG = ("seconds since 2001-01-31 00:00:00", "proleptic_gregorian")


def test_build_release_state_offsets():
    """build_release_state(release_offsets=...) places each pulse at its explicit
    offset, composes with the 4th seed column, returns the trivial schedule when
    all offsets are zero, and refuses length mismatches or pulse_interval > 0."""
    st = build_release_state(
        np.array([1.0, 2.0]),
        np.array([0.0, 0.0]),
        n_pulses=2,
        pulse_interval=0.0,
        dt=3600.0,
        release_offsets=[0.0, 7200.0],
    )
    np.testing.assert_array_equal(st.release_step, [0, 0, 2, 2])
    np.testing.assert_array_equal(st.status, [1, 1, 4, 4])

    st_col = build_release_state(
        np.array([1.0, 2.0]),
        np.array([0.0, 0.0]),
        release_sec=np.array([0.0, 3600.0]),
        n_pulses=2,
        pulse_interval=0.0,
        dt=3600.0,
        release_offsets=[0.0, 7200.0],
    )
    np.testing.assert_array_equal(st_col.release_step, [0, 1, 2, 3])

    # Trivial zero offset gives release_step=None; non-zero single offset schedules release
    st_triv = build_release_state(
        np.array([1.0, 2.0]),
        np.array([0.0, 0.0]),
        n_pulses=1,
        pulse_interval=0.0,
        dt=3600.0,
        release_offsets=[0.0],
    )
    assert st_triv.release_step is None
    assert np.all(st_triv.status == ParticleStatus.ALIVE)

    st_single_delayed = build_release_state(
        np.array([1.0]),
        np.array([0.0]),
        n_pulses=1,
        pulse_interval=0.0,
        dt=3600.0,
        release_offsets=[7200.0],
    )
    np.testing.assert_array_equal(st_single_delayed.release_step, [2])
    np.testing.assert_array_equal(st_single_delayed.status, [ParticleStatus.NOT_RELEASED])

    # Length mismatch and non-zero pulse_interval are refused
    with pytest.raises(ValueError, match="release_offsets"):
        build_release_state(
            [1.0], [0.0], n_pulses=2, pulse_interval=0.0, dt=3600.0,
            release_offsets=[0.0],
        )
    with pytest.raises(ValueError, match="pulse_interval"):
        build_release_state(
            [1.0], [0.0], n_pulses=2, pulse_interval=3600.0, dt=3600.0,
            release_offsets=[0.0, 7200.0],
        )


def test_release_date_offsets_forward():
    """Forward calendar dates convert to exact k * |dt| float64 offsets with no
    off-grid warning when passed to build_release_state."""
    offs = release_date_offsets(
        ["2001-01-31T00:00", "2001-01-31T06:00", "2001-02-01"],
        t_g0=0.0,
        epoch=EPOCH_GREG,
        dt=3600.0,
        direction=1,
        n_steps=48,
    )
    assert offs.dtype == np.float64
    np.testing.assert_array_equal(offs, [0.0, 21600.0, 86400.0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        st = build_release_state(
            [1.0], [0.0], n_pulses=3, pulse_interval=0.0, dt=3600.0,
            release_offsets=offs,
        )
    assert len(caught) == 0
    np.testing.assert_array_equal(st.release_step, [0, 6, 24])


def test_release_date_offsets_refusals():
    """Each invalid release_dates input fails with a specific message naming the
    key and cause.  Mutating the order check, grid band or window bound fails one
    of these assertions."""
    # Missing epoch
    with pytest.raises(ValueError, match="calendar epoch"):
        release_date_offsets(
            ["2001-01-31T00:00"], t_g0=0.0, epoch=None,
            dt=3600.0, direction=1, n_steps=48,
        )

    # Off the step grid: message names both nearest valid ISO instants
    with pytest.raises(ValueError, match="whole number of steps") as exc_off:
        release_date_offsets(
            ["2001-01-31T00:30"], t_g0=0.0, epoch=EPOCH_GREG,
            dt=3600.0, direction=1, n_steps=48,
        )
    msg_off = str(exc_off.value)
    assert "time.release_dates" in msg_off
    assert "2001-01-31T00:00" in msg_off
    assert "2001-01-31T01:00" in msg_off

    # Reversed order
    with pytest.raises(ValueError, match="strictly ordered"):
        release_date_offsets(
            ["2001-01-31T06:00", "2001-01-31T00:00"], t_g0=0.0, epoch=EPOCH_GREG,
            dt=3600.0, direction=1, n_steps=48,
        )

    # Duplicate date
    with pytest.raises(ValueError, match="strictly ordered"):
        release_date_offsets(
            ["2001-01-31T06:00", "2001-01-31T06:00"], t_g0=0.0, epoch=EPOCH_GREG,
            dt=3600.0, direction=1, n_steps=48,
        )

    # Distinct timestamps within the band that snap to the same step (k[1] == k[0])
    with pytest.raises(ValueError, match="strictly ordered"):
        release_date_offsets(
            ["2001-01-31T00:00:00", "2001-01-31T00:00:00.01"],
            t_g0=0.0, epoch=EPOCH_GREG, dt=3600.0, direction=1, n_steps=48,
        )

    # Before run start
    with pytest.raises(ValueError, match="before the run start"):
        release_date_offsets(
            ["2001-01-30T23:00"], t_g0=0.0, epoch=EPOCH_GREG,
            dt=3600.0, direction=1, n_steps=48,
        )

    # Outside run window (step 48 > 47)
    with pytest.raises(ValueError, match="outside the run window"):
        release_date_offsets(
            ["2001-02-02T00:00"], t_g0=0.0, epoch=EPOCH_GREG,
            dt=3600.0, direction=1, n_steps=48,
        )

    # Non-existent calendar date
    with pytest.raises(ValueError, match="not a date of the calendar 'proleptic_gregorian'"):
        release_date_offsets(
            ["2001-02-30"], t_g0=0.0, epoch=EPOCH_GREG,
            dt=3600.0, direction=1, n_steps=48,
        )


def test_release_date_offsets_360_day():
    """Dates are interpreted in the dataset's own calendar (e.g. 2001-02-30 in 360_day)."""
    epoch_360 = ("seconds since 2001-01-30 00:00:00", "360_day")
    offs = release_date_offsets(
        ["2001-02-30"],
        t_g0=0.0,
        epoch=epoch_360,
        dt=86400.0,
        direction=1,
        n_steps=40,
    )
    np.testing.assert_array_equal(offs, [2592000.0])


def test_release_date_offsets_backward():
    """Backward runs measure offsets along direction=-1 and require strictly
    decreasing calendar dates."""
    offs = release_date_offsets(
        ["2001-01-31T12:00", "2001-01-31T00:00"],
        t_g0=86400.0,
        epoch=EPOCH_GREG,
        dt=3600.0,
        direction=-1,
        n_steps=48,
    )
    np.testing.assert_array_equal(offs, [43200.0, 86400.0])

    with pytest.raises(ValueError, match="strictly ordered"):
        release_date_offsets(
            ["2001-01-31T00:00", "2001-01-31T12:00"],
            t_g0=86400.0,
            epoch=EPOCH_GREG,
            dt=3600.0,
            direction=-1,
            n_steps=48,
        )

    # Backward off-grid hint names the two bracketing instants along direction=-1
    with pytest.raises(ValueError, match="whole number of steps") as exc_bw:
        release_date_offsets(
            ["2001-01-31T23:30"],
            t_g0=86400.0,
            epoch=EPOCH_GREG,
            dt=3600.0,
            direction=-1,
            n_steps=48,
        )
    msg_bw = str(exc_bw.value)
    assert "2001-02-01T00:00" in msg_bw
    assert "2001-01-31T23:00" in msg_bw


def test_release_clock_origin():
    """release_clock_origin matches the record clock origin for realization 0 at
    start_step_i=0 in interpolated and discrete modes, and refuses out-of-range
    start_idx or missing file_times."""
    ft = np.array([0.0, 3600.0, 7200.0])
    assert release_clock_origin(
        temporal_interp=True, sim_time_start=5400.0, start_idx=0,
        file_times=ft, n_time_total=3, dt=3600.0,
    ) == 5400.0
    assert release_clock_origin(
        temporal_interp=True, sim_time_start=None, start_idx=2,
        file_times=ft, n_time_total=3, dt=3600.0,
    ) == 7200.0
    assert release_clock_origin(
        temporal_interp=False, sim_time_start=None, start_idx=1,
        file_times=ft, n_time_total=3, dt=3600.0,
    ) == 3600.0
    assert release_clock_origin(
        temporal_interp=False, sim_time_start=None, start_idx=0,
        file_times=np.array([100.0]), n_time_total=1, dt=3600.0,
    ) == 100.0

    with pytest.raises(ValueError, match="start on a record"):
        release_clock_origin(
            temporal_interp=False, sim_time_start=None, start_idx=3,
            file_times=ft, n_time_total=3, dt=3600.0,
        )
    with pytest.raises(ValueError, match="calendar epoch"):
        release_clock_origin(
            temporal_interp=False, sim_time_start=None, start_idx=0,
            file_times=None, n_time_total=3, dt=3600.0,
        )


def test_release_schedule_rows():
    """release_schedule_rows produces (pulse, offset_s, release_step, last_step_of_motion)
    tuples for interval and explicit-offset schedules."""
    rows = release_schedule_rows(
        n_pulses=3, pulse_interval=7200.0, release_offsets=None,
        dt=3600.0, max_age_steps=4,
    )
    assert rows == [(0, 0.0, 0, 3), (1, 7200.0, 2, 5), (2, 14400.0, 4, 7)]

    rows_no_age = release_schedule_rows(
        n_pulses=3, pulse_interval=7200.0, release_offsets=None,
        dt=3600.0, max_age_steps=None,
    )
    assert rows_no_age == [(0, 0.0, 0, None), (1, 7200.0, 2, None), (2, 14400.0, 4, None)]

    rows_offs = release_schedule_rows(
        n_pulses=2, pulse_interval=0.0,
        release_offsets=np.array([0.0, 21600.0]),
        dt=3600.0, max_age_steps=4,
    )
    assert rows_offs == [(0, 0.0, 0, 3), (1, 21600.0, 6, 9)]


def test_parse_iso_date():
    """parse_iso_date parses ISO date/time components and reproduces the exact
    error text of tracking._iso_components for the default key."""
    from kelp.tracking import _iso_components

    assert parse_iso_date("2001-01-31") == (2001, 1, 31, 0, 0, 0, 0)
    assert parse_iso_date("2001-01-31 06:30:15.5") == (2001, 1, 31, 6, 30, 15, 500000)

    with pytest.raises(ValueError) as exc_new:
        parse_iso_date("31.01.2001")
    with pytest.raises(ValueError) as exc_old:
        _iso_components("31.01.2001")
    assert str(exc_new.value) == str(exc_old.value)


def test_time_config_keys(tmp_path):
    """TimeConfig validates max_age_days and release_dates, normalizes YAML dates
    to strings, sets n_pulses, supports dataclasses.replace, and refuses invalid
    types and conflicting options."""
    for bad in (0, -1, float("nan"), float("inf"), True, "1"):
        with pytest.raises(ValueError, match="time.max_age_days"):
            TimeConfig(max_age_days=bad)
    assert TimeConfig(max_age_days=2).max_age_days == 2.0

    t = TimeConfig(release_dates=[datetime.date(2001, 1, 31), "2001-02-01T00:00"])
    assert t.release_dates == ["2001-01-31", "2001-02-01T00:00"]
    assert t.n_pulses == 2
    assert dataclasses.replace(t, n_steps=5).n_pulses == 2

    with pytest.raises(ValueError, match="pulse_interval"):
        TimeConfig(release_dates=["2001-01-31", "2001-02-01"], pulse_interval=3600.0)
    with pytest.raises(ValueError, match="pulse_interval"):
        TimeConfig(release_dates=["2001-01-31", "2001-02-01"], pulse_interval=-3600.0)
    with pytest.raises(ValueError, match="n_pulses"):
        TimeConfig(release_dates=["2001-01-31", "2001-02-01"], n_pulses=3)
    with pytest.raises(ValueError, match="num_runs"):
        TimeConfig(release_dates=["2001-01-31", "2001-02-01"], num_runs=2)
    with pytest.raises(ValueError, match="release_dates"):
        TimeConfig(release_dates=[])
    with pytest.raises(ValueError, match="release_dates"):
        TimeConfig(release_dates=[20010131])
    with pytest.raises(ValueError, match="release_dates"):
        TimeConfig(release_dates="2001-01-31")
    with pytest.raises(ValueError, match="release_dates"):
        TimeConfig(release_dates=[True])

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(textwrap.dedent("""\
        mode:
        numerics:
          dt: 3600
        mesh:
          type: fesom2
          meshpath: m.nc
        data:
          ncinput: d.nc
        time:
          n_steps: 48
          max_age_days: 1
          release_dates:
            - 2001-01-31
            - 2001-02-01T06:00
    """))
    cfg = load_config(str(cfg_path))
    assert cfg.time.max_age_days == 1.0
    assert cfg.time.release_dates == ["2001-01-31", "2001-02-01T06:00"]
    assert all(isinstance(d, str) for d in cfg.time.release_dates)
    assert cfg.time.n_pulses == 2

    # load_config refuses explicit n_pulses > 1 (even when == len(dates)) and any pulse_interval != 0
    bad_np = tmp_path / "bad_np.yaml"
    bad_np.write_text(textwrap.dedent("""\
        mode:
        numerics:
          dt: 3600
        mesh:
          type: fesom2
          meshpath: m.nc
        data:
          ncinput: d.nc
        time:
          n_steps: 48
          n_pulses: 2
          release_dates:
            - 2001-01-31
            - 2001-02-01
    """))
    with pytest.raises(ValueError, match="n_pulses"):
        load_config(str(bad_np))

    bad_pi = tmp_path / "bad_pi.yaml"
    bad_pi.write_text(textwrap.dedent("""\
        mode:
        numerics:
          dt: 3600
        mesh:
          type: fesom2
          meshpath: m.nc
        data:
          ncinput: d.nc
        time:
          n_steps: 48
          pulse_interval: -3600
          release_dates:
            - 2001-01-31
            - 2001-02-01
    """))
    with pytest.raises(ValueError, match="pulse_interval"):
        load_config(str(bad_pi))

    # case_2d_yaml omits n_pulses when release_dates is set so load_config accepts it
    from tests import _stats_synth as synth
    yp = synth.case_2d_yaml(
        tmp_path / "synth_dates",
        n_steps=48,
        release_dates=["2001-01-31T00:00", "2001-02-01T00:00"],
    )
    loaded_synth = load_config(str(yp))
    assert loaded_synth.time.release_dates == ["2001-01-31T00:00", "2001-02-01T00:00"]
    assert loaded_synth.time.n_pulses == 2


def test_resolve_particle_offset(tmp_path):
    """resolve_particle_offset agrees across seed header and config offset, refuses
    disagreement, and refuses any shard header or data.particle_offset (including 0)
    when n_pulses > 1."""
    plain = tmp_path / "plain.dat"
    plain.write_text("1.0 2.0\n")
    shard0 = tmp_path / "shard0.dat"
    shard0.write_text("# kelp particle_offset 0\n1.0 2.0\n")
    shard5 = tmp_path / "shard5.dat"
    shard5.write_text("# kelp particle_offset 5\n1.0 2.0\n")

    assert resolve_particle_offset(str(plain), None, n_pulses=1) == 0
    assert resolve_particle_offset(str(plain), None, n_pulses=3) == 0
    assert resolve_particle_offset(str(shard0), None, n_pulses=1) == 0
    assert resolve_particle_offset(str(shard5), None, n_pulses=1) == 5
    assert resolve_particle_offset(str(shard5), 5, n_pulses=1) == 5
    assert resolve_particle_offset(str(plain), 7, n_pulses=1) == 7
    assert resolve_particle_offset(None, 7, n_pulses=1) == 7

    # Disagreement between header and config offset
    with pytest.raises(ValueError, match="disagrees"):
        resolve_particle_offset(str(shard5), 10, n_pulses=1)

    # Pulsed run refused with shard-0 header, non-zero header, or config offset 0
    with pytest.raises(ValueError, match="cannot be sharded"):
        resolve_particle_offset(str(shard0), None, n_pulses=2)
    with pytest.raises(ValueError, match="cannot be sharded"):
        resolve_particle_offset(str(shard5), None, n_pulses=2)
    with pytest.raises(ValueError, match="cannot be sharded"):
        resolve_particle_offset(str(plain), 0, n_pulses=2)
    with pytest.raises(ValueError, match="cannot be sharded"):
        resolve_particle_offset(None, 0, n_pulses=2)


def test_release_date_offsets_window_before_grid():
    """A date outside the run window is refused as outside the window, naming
    its first and last instants, before the whole-step check (whose nearest
    valid instants would lie outside the window too); a date within the band
    of step 0 or of the last step still snaps onto it."""
    kw = dict(t_g0=0.0, epoch=EPOCH_GREG, dt=3600.0, direction=1, n_steps=48)
    for date in ("2001-01-30T23:30", "2001-02-01T23:30"):
        with pytest.raises(ValueError, match="outside the run window") as exc:
            release_date_offsets([date], **kw)
        msg = str(exc.value)
        assert "whole number" not in msg
        assert "2001-01-31T00:00:00" in msg and "2001-02-01T23:00:00" in msg
        assert "2001-01-30T23:00" not in msg
    # within the band (1e-5 * 3600 s = 0.036 s) of step 0 and of step 47
    np.testing.assert_array_equal(
        release_date_offsets(["2001-01-30T23:59:59.99"], **kw), [0.0])
    np.testing.assert_array_equal(
        release_date_offsets(["2001-02-01T23:00:00.01"], **kw), [47 * 3600.0])

    # backward: the window runs from the start back to the last step
    with pytest.raises(ValueError, match="outside the run window") as exc_bw:
        release_date_offsets(["2001-01-31T00:30"], t_g0=86400.0, epoch=EPOCH_GREG,
                             dt=3600.0, direction=-1, n_steps=24)
    msg_bw = str(exc_bw.value)
    assert "2001-02-01T00:00:00" in msg_bw and "2001-01-31T01:00:00" in msg_bw


def test_release_date_offsets_noleap():
    """On a noleap calendar 2000-02-29 is no date, and 2000-02-28 to
    2000-03-01 is one day."""
    epoch = ("seconds since 2000-02-28 00:00:00", "noleap")
    kw = dict(t_g0=0.0, epoch=epoch, dt=86400.0, direction=1, n_steps=3)
    with pytest.raises(ValueError, match="not a date of the calendar 'noleap'"):
        release_date_offsets(["2000-02-29"], **kw)
    np.testing.assert_array_equal(
        release_date_offsets(["2000-02-28", "2000-03-01"], **kw), [0.0, 86400.0])


def _write_cfg(path, time_lines):
    path.write_text(textwrap.dedent("""\
        mode:
        numerics:
          dt: 3600
        mesh:
          type: fesom2
          meshpath: m.nc
        data:
          ncinput: d.nc
        time:
          n_steps: 48
    """) + "".join(f"  {line}\n" for line in time_lines))
    return str(path)


def test_release_dates_refuse_boolean_pulse_keys(tmp_path):
    """Next to time.release_dates, a boolean n_pulses or pulse_interval is
    refused by load_config (True equals 1 and False equals 0 in Python, so
    neither passed before), and an explicit n_pulses that does not equal the
    number of dates is named as such, not as "> 1"."""
    dates = ["release_dates:", "  - 2001-01-31", "  - 2001-02-01"]
    with pytest.raises(ValueError, match="n_pulses|pulse_interval"):
        load_config(_write_cfg(tmp_path / "both.yaml",
                               ["n_pulses: true", "pulse_interval: false"] + dates))
    with pytest.raises(ValueError, match="time.n_pulses must be an integer"):
        load_config(_write_cfg(tmp_path / "np.yaml", ["n_pulses: true"] + dates))
    with pytest.raises(ValueError, match="time.pulse_interval must be a number"):
        load_config(_write_cfg(tmp_path / "pi.yaml", ["pulse_interval: false"] + dates))
    for bad in (0, -1, 3):
        with pytest.raises(ValueError, match="does not equal the number") as exc:
            TimeConfig(release_dates=["2001-01-31", "2001-02-01"], n_pulses=bad)
        assert "> 1" not in str(exc.value)
    # unchanged acceptance: omitted keys, n_pulses 1 or the number of dates
    assert load_config(_write_cfg(tmp_path / "ok.yaml", dates)).time.n_pulses == 2
    assert TimeConfig(release_dates=["2001-01-31", "2001-02-01"], n_pulses=2).n_pulses == 2
    assert TimeConfig(release_dates=["2001-01-31", "2001-02-01"],
                      pulse_interval=0.0).pulse_interval == 0.0
