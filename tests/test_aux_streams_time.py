"""Auxiliary streams on the run clock: placement, calendars, the records of a
sample time, the stage clock, coverage, regular stamps of means, cadence, and
the preflight seam (``engine/streams.py``, ``tracking._step_clock``).

The run clock counts seconds from the primary's first raw record.  A stream's
instants are placed in its own calendar (one CF class with the run's), shifted
to midpoints under ``time_averaging: mean``; a sample time on a record reads
that record alone, between two records both.  Every sample time comes from the
loop's own ``(t_start, step_len)`` walk (``planned_steps``), replayed without a
field read; coverage, regularity and cadence are checked per realization
before any output.

Expected instants are computed with ``cftime`` directly in the tests.  Each
test names the mutant that turns it red.
"""
from __future__ import annotations

import io
import math
import re
import warnings
from contextlib import redirect_stdout
from datetime import timedelta
from pathlib import Path

import cftime
import numpy as np
from kelp.api import ops
import pytest
import xarray as xr

from kelp.core.config import AuxStreamConfig, AuxVariable
from kelp.engine import streams as st
from kelp.readers.streams import SourceVar

ORIGIN = "seconds since 2005-01-01 00:00:00"
H = 3600.0
DAY = 86400.0


# ---------------------------------------------------------------------------
# helpers: axes
# ---------------------------------------------------------------------------

def _d(*a, calendar="standard"):
    return cftime.datetime(*a, calendar=calendar)


def _sv(stamps, instants=None, *, calendar="standard", name="v"):
    """A SourceVar of the given cftime stamps (instants default to the stamps)."""
    stamps = np.asarray(list(stamps), dtype=object)
    inst = stamps if instants is None else np.asarray(list(instants), dtype=object)
    return SourceVar(name=name, files=("f.nc",), source_stamps=stamps, instants=inst,
                     source_labels=tuple(t.isoformat() for t in stamps), windows=None,
                     calendar=calendar, units_attr=None)


def _spec(**kw):
    if not any(k in kw for k in ("time_averaging", "time_stamp")):
        kw["time_averaging"] = "instant"
    return AuxStreamConfig(name=kw.pop("name", "ocean"), reader="cf_latlon", path=("f.nc",),
                           variables=(AuxVariable("chl", ("PhyChl",)),), **kw)


def _num(dates, units=ORIGIN, calendar="standard"):
    return np.asarray(cftime.date2num(list(dates), units, calendar=calendar), dtype=np.float64)


def _axis(seconds, *, name="ocean", source=None, labels=None, months=None):
    seconds = np.asarray(seconds, dtype=np.float64)
    src = seconds - seconds[0] if source is None else np.asarray(source, dtype=np.float64)
    return st.PlacedAxis(
        name=name, seconds=seconds, source_seconds=src,
        source_labels=tuple(labels or (f"r{k}" for k in range(seconds.size))),
        months=np.zeros(seconds.size, dtype=np.int64) if months is None else months,
        calendar="standard", clock_text="time_averaging: instant", origin_units=ORIGIN,
        run_calendar="standard")


# ---------------------------------------------------------------------------
# 1. the step clock refactor
# ---------------------------------------------------------------------------

def _old_clock(sim_time, bracket, dt_to_next, dt, direction, _rk_snap, _snap, file_times,
               n_time_total, on_exhausted, cyc):
    """The loop's lines before the refactor, verbatim."""
    from kelp.tracking import _step_end_on_record
    step_len = dt
    sim_time_end = None
    if (_rk_snap and dt_to_next is not None
            and abs(dt - dt_to_next) <= _snap):
        step_len = dt_to_next
        sim_time_end = _step_end_on_record(
            sim_time, bracket[4], dt_to_next, direction, file_times,
            n_time_total, on_exhausted, cyc)
    elif dt_to_next is not None and dt_to_next < dt <= dt_to_next + _snap:
        dt_to_next = dt
    return step_len, sim_time_end, dt_to_next


def _old_payload_dt(bracket, direction):
    """``_build_vel_payload``'s dt_to_next before the refactor, verbatim."""
    idx_a, idx_b, ta, tb, sim_time_wrapped = bracket
    if idx_a == idx_b:
        return None
    if direction >= 0:
        return tb - sim_time_wrapped
    dt_to_prev = sim_time_wrapped - ta
    if dt_to_prev <= 1e-6:
        return None
    return dt_to_prev


def test_step_clock_refactor_identity(monkeypatch):
    """``_step_clock`` equals the loop's old lines on 2 000 random cases (both branches,
    both directions, both snap modes), and ``_bracket_dt_to_next`` the old payload
    arithmetic and ``_build_vel_payload``'s value on a cached dataset.  Mutant: the
    ``elif`` branch dropped -> red."""
    from kelp.tracking import (_bracket_dt_to_next, _build_vel_payload, _resolve_time_bracket,
                               _snapshot_band, _step_clock)
    rng = np.random.default_rng(7)
    ft = np.arange(30, dtype=np.float64) * H
    n = ft.size
    seen = {"snap": 0, "elif": 0, "none": 0}
    for _ in range(2000):
        direction = int(rng.choice([1, -1]))
        dt = float(rng.choice([H, H - 0.03, H + 0.02, 1800.0, H * 1.5]))
        rk = bool(rng.integers(0, 2))
        snap = _snapshot_band(dt) if rk else 5e-10 * max(dt, 1.0)
        base = float(rng.integers(1, n - 2)) * H
        sim_time = base + float(rng.choice([0.0, 1e-3, -1e-3, 0.5 * H, rng.uniform(-H, H)]))
        bracket = _resolve_time_bracket(sim_time, ft, n, "stop", direction=direction,
                                        cycle=None, snap=snap)
        if bracket is None:
            continue
        dtn = _bracket_dt_to_next(bracket, direction)
        assert dtn == _old_payload_dt(bracket, direction)
        if dtn is not None and rng.random() < 0.5:
            dtn = dt + float(rng.choice([0.0, snap * 0.5, -snap * 0.5, snap * 2, -snap * 2]))
            dtn = max(dtn, 1.0)
        old = _old_clock(sim_time, bracket, dtn, dt, direction, rk, snap, ft, n, "stop", None)
        new = _step_clock(sim_time, bracket if rk else None, dtn, dt, direction, rk_snap=rk,
                          snap=snap, file_times=ft, n_time_total=n, on_exhausted="stop",
                          cycle=None)
        assert new == old
        seen["snap" if old[1] is not None else ("elif" if old[2] != dtn else "none")] += 1
    assert min(seen.values()) > 20, seen

    class _Cache:
        def get(self, idx, *a, **k):
            from types import SimpleNamespace
            return SimpleNamespace(idx=idx, uv_layout="node")

        def evict_except(self, keep):
            pass

    import kelp.tracking as tr
    monkeypatch.setattr(tr, "LazyLerpField", lambda a, b, alpha: (a, b, alpha))
    for direction in (1, -1):
        for t in (3.0 * H, 3.0 * H + 100.0, 3.0 * H - 1e-7, 3.5 * H):
            bracket = _resolve_time_bracket(t, ft, n, "stop", direction=direction, cycle=None,
                                            snap=1e-6)
            got = _build_vel_payload(bracket, _Cache(), None, None, None, None,
                                     direction=direction)[2]
            assert got == _bracket_dt_to_next(bracket, direction) == _old_payload_dt(
                bracket, direction)


def test_stream_band_is_the_run_band():
    """The stream band is the run's snapshot band. Mutant: ``1e-6`` -> red."""
    from kelp.tracking import _snapshot_band
    for dt in (0.5, 1.0, 600.0, 3599.97, -3600.0, 86400.0):
        assert st.stream_band(dt) == _snapshot_band(dt)


# ---------------------------------------------------------------------------
# 3. placement under the three clock forms
# ---------------------------------------------------------------------------

def test_start_stamp_window_centre(tmp_path):
    """Hourly means stamped at the window START with ``time_stamp: start``,
    ``time_window: 1 h`` are placed at ``HH:30``; the same end-stamped means under
    ``time_averaging: mean`` at the midpoints (the first half an interval early);
    ``instant`` keeps the stamps.  Mutants: no midpoint shift -> red; the stamp read as
    the instant (the resolved centre ignored) -> red."""
    from tests.test_cf_latlon import _cf_file, _field, _open
    from tests.test_cf_latlon import _spec as cf_spec
    from kelp.readers.streams import source_vars

    n = 6
    start = _cf_file(tmp_path / "start.nc", {"swr": _field(n)}, list(range(n)))
    end = _cf_file(tmp_path / "end.nc", {"swr": _field(n)}, list(range(1, n + 1)))

    def placed(path, **kw):
        spec = cf_spec([path], {"swr": "swr"}, **kw)
        ds, _grid = _open(spec)
        return st.place_stream("atmos", spec, source_vars(ds)[0], ORIGIN, "standard")

    ax = placed(start, time_stamp="start", time_window="1 h")
    want = _num([_d(2005, 1, 1, k, 30) for k in range(n)])
    np.testing.assert_array_equal(ax.seconds, want)
    assert ax.source_labels[0] == "2005-01-01T00:00:00"
    np.testing.assert_array_equal(ax.source_seconds, np.arange(n) * H)
    ax = placed(end, time_averaging="mean")
    want = _num([_d(2005, 1, 1, k, 30) for k in range(n)])
    np.testing.assert_array_equal(ax.seconds, want)
    assert ax.seconds[0] == 0.5 * H
    ax = placed(end, time_averaging="instant")
    np.testing.assert_array_equal(ax.seconds, _num([_d(2005, 1, 1, k + 1) for k in range(n)]))
    assert ax.clock_text == "time_averaging: instant"


# ---------------------------------------------------------------------------
# 4. calendar classes
# ---------------------------------------------------------------------------

def test_calendar_classes():
    """One CF class: ``noleap`` on a ``noleap`` run across 28 February 2004 (no 29th);
    ``proleptic_gregorian`` on a ``standard`` run placed at the seconds of the
    ``standard`` copy; refused: ``noleap`` on ``standard`` (naming both), a record or an
    origin before 1582-10-15 in the mixed class, a run without a calendar epoch.
    Mutants: ``noleap`` put in the Gregorian class -> red; the origin not recalendared
    (no check of the two labels) -> red."""
    assert st.calendar_class("standard") == st.calendar_class("gregorian") == \
        st.calendar_class("proleptic_gregorian") == "gregorian"
    assert st.calendar_class("noleap") == st.calendar_class("365_day") == "noleap"
    assert st.calendar_class("all_leap") == st.calendar_class("366_day") == "all_leap"
    assert st.calendar_class("360_day") == "360_day"
    assert st.calendar_class("julian") == "julian"
    spec = _spec()
    units = "seconds since 2004-01-01 00:00:00"
    nl = [_d(2004, 2, 27, calendar="noleap"), _d(2004, 2, 28, calendar="noleap"),
          _d(2004, 3, 1, calendar="noleap")]
    ax = st.place_stream("ocean", spec, _sv(nl, calendar="noleap"), units, "noleap")
    np.testing.assert_array_equal(ax.seconds, _num(nl, units, "noleap"))
    assert np.all(np.diff(ax.seconds) == DAY)
    pg = [_d(2005, 3, 1, k, calendar="proleptic_gregorian") for k in range(3)]
    sd = [_d(2005, 3, 1, k, calendar="standard") for k in range(3)]
    a = st.place_stream("ocean", spec, _sv(pg, calendar="proleptic_gregorian"), ORIGIN,
                        "standard")
    b = st.place_stream("ocean", spec, _sv(sd), ORIGIN, "standard")
    np.testing.assert_array_equal(a.seconds, b.seconds)
    np.testing.assert_array_equal(a.seconds, _num(sd))
    with pytest.raises(ValueError) as exc:
        st.place_stream("ocean", spec, _sv(nl, calendar="noleap"), ORIGIN, "standard")
    assert "noleap" in str(exc.value) and "standard" in str(exc.value)
    assert str(exc.value).startswith("data.aux_streams.ocean: ")
    old = [_d(1500, 1, 1, calendar="proleptic_gregorian"),
           _d(1600, 1, 1, calendar="proleptic_gregorian")]
    with pytest.raises(ValueError, match="1582-10-15"):
        st.place_stream("ocean", spec, _sv(old, calendar="proleptic_gregorian"),
                        "seconds since 1600-01-01 00:00:00", "standard")
    with pytest.raises(ValueError, match="origin .*1582-10-15"):
        st.place_stream("ocean", spec, _sv(pg, calendar="proleptic_gregorian"),
                        "seconds since 1500-01-01 00:00:00", "standard")
    # one label on both sides: no condition on the date
    ax = st.place_stream("ocean", spec, _sv(old, calendar="proleptic_gregorian"),
                         "seconds since 1500-01-01 00:00:00", "proleptic_gregorian")
    assert ax.seconds[0] == 0.0
    with pytest.raises(ValueError, match="no calendar epoch"):
        st.place_stream("ocean", spec, _sv(sd), None, None)


# ---------------------------------------------------------------------------
# 5., 6. the records of a sample time
# ---------------------------------------------------------------------------

def _sample(f, s, T, band):
    """The value and ok of one sample of the per-record values ``f`` at ``s`` (the
    blend of design section 4)."""
    ia, ib, alpha = st.stream_records(s, T, band)
    if ia == ib:
        v = f[ia]
    else:
        v = (1.0 - alpha) * f[ia] + alpha * f[ib]
    return v, int(np.isfinite(v))


def test_exact_instant_reads_record_alone():
    """On a record (exactly, or within ``0.9·band``) that record alone, whatever the
    neighbours hold; the last instant ``(n−1, n−1, 0)``; between records the linear
    weight; outside the closed span refused.  Mutant: an exact instant blended with its
    neighbour (``(k, k+1, 0.0)``) -> red (``0·NaN``)."""
    T = np.arange(5, dtype=np.float64) * H + 7.0
    f = np.array([1.0, np.nan, 3.0, np.nan, 5.0])
    band = st.stream_band(H)
    for k in (0, 2, 4):
        for s in (T[k], T[k] + 0.9 * band, T[k] - 0.9 * band):
            assert st.stream_records(s, T, band) == (k, k, 0.0)
            assert _sample(f, s, T, band) == (f[k], 1)
    assert st.stream_records(T[-1], T, band) == (4, 4, 0.0)
    ia, ib, alpha = st.stream_records(T[1] + 900.0, T, band)
    assert (ia, ib) == (1, 2) and alpha == 900.0 / H
    for s in (T[0] - 2 * band, T[-1] + 2 * band):
        with pytest.raises(ValueError):
            st.stream_records(s, T, band)
    # the vectorised form agrees with the scalar one
    ss = np.concatenate([T, T + 0.9 * band, T[:-1] + 1000.0, T[1:] - 0.9 * band])
    ia, ib = st._records_of(ss, T, band)
    for s, a, b in zip(ss, ia, ib):
        assert st.stream_records(s, T, band)[:2] == (a, b)


def test_backward_last_stage_on_first_record_reads_it_alone():
    """A backward time-interpolated RK4 step from the primary's record 1 with ``dt =
    3599.97 s``: the loop snaps it to the record (3600 s), so its last stage lands on the
    primary's record 0; a stream whose records sit 0.02 s before the primary's reads its
    first record alone there (0.02 s, inside the 0.036 s band), the coverage accepts.
    Mutant: the planned step length taken as the nominal ``dt`` -> red (the last stage at
    0.03 s, 0.05 s from the record: a blend with the NaN neighbour)."""
    ft = np.arange(10, dtype=np.float64) * H
    dt = 3599.97
    band = st.stream_band(dt)
    steps = st.planned_steps(use_tinterp=True, multistage=True, file_times=ft, n_time_total=10,
                             on_exhausted="stop", cycle=None, dt=dt, direction=-1,
                             sim_time_start=None, t_g0=None, start_step=0, n_steps=1,
                             snap=None, start_time_idx=1)
    np.testing.assert_array_equal(steps, [[H, H]])
    last = st.stage_times(steps[-1, 0], steps[-1, 1], -1.0, st.STAGE_C["rk4"])
    assert last[-1] == 0.0
    ax = _axis(ft[:4] - 0.02)
    times = st.planned_sample_times(steps, st.STAGE_C["rk4"], passive=False, active=True,
                                    plan_end=False, time_dir=-1.0)
    st.check_coverage(ax, times, band, where="data.aux_streams.ocean")
    assert st.stream_records(last[-1], ax.seconds, band) == (0, 0, 0.0)
    f = np.array([2.0, np.nan, np.nan, np.nan])
    assert _sample(f, last[-1], ax.seconds, band) == (2.0, 1)


# ---------------------------------------------------------------------------
# 7., 12. coverage
# ---------------------------------------------------------------------------

def test_coverage_closed_span():
    """Samples exactly on the first or the last record are covered, forward and backward;
    a sample ``2·band`` past the last record is refused naming the stream's first and last
    placed instants and the span the run samples; an RK4 run whose last stage passes the
    last record is refused.  Mutant: coverage without the last stage -> red."""
    band = st.stream_band(H)
    ax = _axis(np.arange(4, dtype=np.float64) * H)
    for direction, t0 in ((1, 0.0), (-1, 3 * H)):
        steps = np.array([[t0 + direction * k * H, H] for k in range(3)])
        times = st.planned_sample_times(steps, st.STAGE_C["rk4"], passive=True, active=True,
                                        plan_end=False, time_dir=float(direction))
        assert times.min() == 0.0 and times.max() == 3 * H
        st.check_coverage(ax, times, band, where="data.aux_streams.ocean")
    with pytest.raises(ValueError) as exc:
        st.check_coverage(ax, np.array([0.0, 3 * H + 2 * band]), band,
                          where="data.aux_streams.ocean")
    msg = str(exc.value)
    assert msg.startswith("data.aux_streams.ocean: the stream ocean does not cover the run")
    assert "2005-01-01T00:00:00 .. 2005-01-01T03:00:00 (placed)" in msg
    assert "the run samples it at 2005-01-01T00:00:00 .. 2005-01-01T03:00:00.07" in msg
    # the dates a run with these records can have, in either direction
    assert ("a run starts at 2005-01-01T00:00:00 at the earliest and ends at 2005-01-01T03:00:00 "
            "at the latest (time.start_date, time.duration_days)") in msg
    with pytest.raises(ValueError, match="a backward run starts at 2005-01-01T03:00:00 at the "
                                         "latest and ends at 2005-01-01T00:00:00 at the earliest"):
        st.check_coverage(ax, np.array([0.0, 5 * H]), band, where="w", direction=-1)
    steps = np.array([[k * H, H] for k in range(4)])          # the last stage at 4 h
    times = st.planned_sample_times(steps, st.STAGE_C["rk4"], passive=True, active=True,
                                    plan_end=False, time_dir=1.0)
    with pytest.raises(ValueError, match="does not cover"):
        st.check_coverage(ax, times, band, where="data.aux_streams.ocean")


def test_plan_end_adds_step_end():
    """``plan_end`` adds ``t_start + time_dir·step_len`` of every step (both directions);
    the coverage then refuses an Euler run whose last step end passes the last record,
    which passive samples alone accept.  Mutant: ``plan_end`` ignored -> red."""
    steps = np.array([[0.0, H], [H, 1800.0], [1.5 * H, H]])
    for d in (1.0, -1.0):
        times = st.planned_sample_times(steps, st.STAGE_C["euler"], passive=True, active=False,
                                        plan_end=True, time_dir=d)
        for t, L in steps:
            assert t + d * L in times
        assert set(times) == set(steps[:, 0]) | set(steps[:, 0] + d * steps[:, 1])
    ax = _axis(np.array([0.0, H, 2 * H]))
    euler = np.array([[0.0, H], [H, H], [2 * H, H]])
    passive = st.planned_sample_times(euler, (0.0,), passive=True, active=False, plan_end=False,
                                      time_dir=1.0)
    st.check_coverage(ax, passive, st.stream_band(H), where="w")
    ended = st.planned_sample_times(euler, (0.0,), passive=True, active=False, plan_end=True,
                                    time_dir=1.0)
    with pytest.raises(ValueError, match="does not cover"):
        st.check_coverage(ax, ended, st.stream_band(H), where="w")
    assert st.stage_ages(10.0, H, st.STAGE_C["rk4"]).tolist() == [10.0, 1810.0, 1810.0, 3610.0]


# ---------------------------------------------------------------------------
# 2., 2b. the planned walk equals the loop's
# ---------------------------------------------------------------------------

def _primary(tmp, n_rec, *, step=H):
    """A FESOM2 2-D patch with hourly node velocities u = 0.1, v = 0; returns
    ``(mesh_path, data_path, seeds)``."""
    from tests._sea_ice_meshes import lonlat_mesh
    from tests._sea_ice_synth import write_fesom2_mesh, write_seeds
    tmp = Path(tmp)
    mesh = lonlat_mesh(0.0, 2.0, 70.0, 72.0, 0.5)
    mp = write_fesom2_mesh(tmp / "mesh", mesh)
    t = np.arange(n_rec, dtype=np.float64) * step
    ds = xr.Dataset(
        {"u": (("time", "nod2"), np.full((n_rec, mesh.n_nodes), 0.1)),
         "v": (("time", "nod2"), np.zeros((n_rec, mesh.n_nodes)))},
        coords={"time": ("time", t, {"units": ORIGIN, "calendar": "standard"})})
    data = tmp / "uv.nc"
    ds.to_netcdf(data)
    seeds = write_seeds(tmp / "seeds.dat", [(1.0, 71.0), (0.7, 70.6)])
    return mp, data, seeds


def _yaml(tmp, mp, data, seeds, *, numerics=None, time=None, mode=None, streams=None,
          modules=None, out="out.nc"):
    from tests._sea_ice_synth import sea_ice_yaml
    num = {"integrator": "rk4", "dt": H, "temporal_interp": True}
    num.update(numerics or {})
    md = {"var_u": "u", "var_v": "v"}
    md.update(mode or {})
    dat = {"ncinput": str(data), "inicloud": str(seeds), "time_averaging": "instant",
           "output_path": str(Path(tmp) / out)}
    if streams:
        dat["aux_streams"] = streams
    return sea_ice_yaml(tmp, mesh={"type": "fesom2", "meshpath": str(mp)}, data=dat, mode=md,
                        numerics=num, time=dict(time or {}), modules=dict(modules or {}))


def _spy_run(monkeypatch, cfg_path):
    """Run the configuration; return the ``(t_start, step_len)`` of every step the loop made
    (the time of the activation call and the step length of the step call)."""
    import kelp.tracking as tr
    from kelp.core.config import load_config
    starts, lens = [], []
    act, direct = tr._activate_and_init, tr._step_direct

    def spy_act(state, g, init_step, t, *a, **k):
        starts.append(float(t))
        return act(state, g, init_step, t, *a, **k)

    def spy_direct(step_fn, state, vel, mesh, step_len, *a, **k):
        lens.append(float(step_len))
        return direct(step_fn, state, vel, mesh, step_len, *a, **k)

    monkeypatch.setattr(tr, "_activate_and_init", spy_act)
    monkeypatch.setattr(tr, "_step_direct", spy_direct)
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr.run_tracking(load_config(str(cfg_path)))
    return np.array(list(zip(starts, lens)), dtype=np.float64).reshape(-1, 2)


def test_planned_steps_equal_loop(tmp_path, monkeypatch):
    """A 2-D time-interpolated RK4 run on hourly records with ``dt = 3599.999 s`` (30 steps,
    forward and backward; the step grid accepts it: 30 steps miss the record by 0.03 s,
    inside the 0.036 s band) and a discrete Euler run: ``planned_steps`` equals the
    ``(t_start, step_len)`` the loop used, and every RK4 step is snapped to 3600 s.
    Mutants: ``_step_clock`` without the snap (``rk_snap`` false) in the walk -> red; the
    planned step length taken as the nominal ``dt`` -> red."""
    mp, data, seeds = _primary(tmp_path, 40)
    ft = np.arange(40, dtype=np.float64) * H
    cases = [("rk4", True, 3599.999, 1, 2), ("rk4", True, 3599.999, -1, 36),
             ("euler", False, H, 1, 3), ("euler", False, H, -1, 33)]
    for k, (integ, tinterp, dt, d, start) in enumerate(cases):
        cfg = _yaml(tmp_path, mp, data, seeds, out=f"o{k}.nc",
                    numerics={"integrator": integ, "dt": dt, "temporal_interp": tinterp},
                    mode={"time_dir": float(d)}, time={"start_time_idx": start, "n_steps": 30})
        loop = _spy_run(monkeypatch, cfg)
        monkeypatch.undo()
        plan = st.planned_steps(use_tinterp=tinterp, multistage=integ != "euler", file_times=ft,
                                n_time_total=40, on_exhausted="stop", cycle=None, dt=dt,
                                direction=d, sim_time_start=None, t_g0=None, start_step=0,
                                n_steps=30, snap=None, start_time_idx=start)
        assert loop.shape == (30, 2), (k, loop.shape)
        np.testing.assert_array_equal(plan, loop)
        if integ == "rk4":
            assert np.all(plan[:, 1] == H)
            np.testing.assert_array_equal(plan[:, 0], ft[start] + d * np.arange(30) * H)


def test_planned_steps_under_cycle_equal_loop(tmp_path, monkeypatch):
    """``on_exhausted: cycle`` on 10 hourly records, 25 steps, two realizations 9 records apart:
    ``planned_steps`` equals the ``(t_start, step_len)`` of the loop over the seams; the second
    realization starts on record 12, in the second pass.  Mutant: the start read from the record
    times without the wrap -> red (no such record)."""
    from kelp.readers import _realization_starts
    mp, data, seeds = _primary(tmp_path, 10)
    ft = np.arange(10, dtype=np.float64) * H
    for k, (integ, tinterp, d) in enumerate((("rk4", True, 1), ("rk4", True, -1),
                                             ("euler", False, 1))):
        cfg = _yaml(tmp_path, mp, data, seeds, out=f"o{k}.nc",
                    numerics={"integrator": integ, "temporal_interp": tinterp},
                    mode={"time_dir": float(d)},
                    time={"start_time_idx": 3, "n_steps": 25, "on_exhausted": "cycle",
                          "num_runs": 2, "run_interval": 9})
        loop = _spy_run(monkeypatch, cfg)
        monkeypatch.undo()
        starts = _realization_starts(3, None, num_runs=2, run_interval=9, file_times=ft,
                                     n_time_total=10, on_exhausted="cycle", dt=H, cyc=None)
        plan = [st.planned_steps(use_tinterp=tinterp, multistage=integ != "euler", file_times=ft,
                                 n_time_total=10, on_exhausted="cycle", cycle=None, dt=H,
                                 direction=d, sim_time_start=sim, t_g0=None, start_step=0,
                                 n_steps=25, snap=None, start_time_idx=idx)
                for idx, sim in starts]
        assert plan[1][0, 0] == 12 * H
        np.testing.assert_array_equal(np.concatenate(plan), loop)


def test_planned_steps_discrete_stop_truncates(tmp_path, monkeypatch):
    """Discrete Euler, 10 records, ``start_time_idx = 6``, ``n_steps = 8``, ``on_exhausted:
    stop``: the loop makes 4 steps forward (records 6-9) and 7 backward (6 … 0); the plan has
    the same rows, and a stream covering only those steps is accepted.  Mutant: no stop in
    the discrete walk -> red (8 rows; the coverage refuses)."""
    mp, data, seeds = _primary(tmp_path, 10)
    ft = np.arange(10, dtype=np.float64) * H
    for d, n_rows in ((1, 4), (-1, 7)):
        cfg = _yaml(tmp_path, mp, data, seeds, out=f"o{d}.nc",
                    numerics={"integrator": "euler", "temporal_interp": False},
                    mode={"time_dir": float(d)}, time={"start_time_idx": 6, "n_steps": 8})
        loop = _spy_run(monkeypatch, cfg)
        monkeypatch.undo()
        plan = st.planned_steps(use_tinterp=False, multistage=False, file_times=ft,
                                n_time_total=10, on_exhausted="stop", cycle=None, dt=H,
                                direction=d, sim_time_start=None, t_g0=None, start_step=0,
                                n_steps=8, snap=None, start_time_idx=6)
        assert loop.shape == (n_rows, 2)
        np.testing.assert_array_equal(plan, loop)
        covered = ft[6:10] if d == 1 else ft[0:7]
        times = st.planned_sample_times(plan, (0.0,), passive=True, active=False,
                                        plan_end=False, time_dir=float(d))
        st.check_coverage(_axis(covered), times, st.stream_band(H), where="w")


# ---------------------------------------------------------------------------
# 8. regular stamps of means
# ---------------------------------------------------------------------------

def _monthly(dates, calendar="standard"):
    stamps = [_d(*x, calendar=calendar) for x in dates]
    return st.place_stream("ocean", _spec(time_averaging="mean"), _sv(stamps), ORIGIN,
                           "standard")


def test_monthly_means_gap(tmp_path):
    """Monthly means stamped 1 Jan, 1 Feb, 1 Apr 2005 under ``mean``: refused (month index
    +1 then +2; the 59-day interval named); under ``time_stamp: end``, ``time_window:
    calendar_month`` refused by the reader (no record covers February).  1 Jan … 1 May:
    with the stamp options at the exact calendar centres (December 2004's and January's
    windows: 31-day January, 28-day February), with ``mean`` and the warning naming the
    stamp options.  Regular daily and yearly (365/366 d) means pass.  A one-step range of
    record 0 alone of the gap series passes on its adjacent interval (31 days); the
    series 1 Jan, 1 Mar (59 days) refuses it.  Mutants: the regularity check off -> red; a
    one-index range skipped -> red."""
    from tests.test_cf_latlon import _cf_file, _field, _open
    from tests.test_cf_latlon import _spec as cf_spec
    from kelp.readers.streams import source_vars

    gap = _monthly([(2005, 1, 1), (2005, 2, 1), (2005, 4, 1)])
    every = np.arange(3)
    with pytest.raises(ValueError) as exc:
        st.check_mean_stamps(gap.source_seconds, gap.months, gap.source_labels, every,
                             name="ocean", n_records=3)
    msg = str(exc.value)
    assert msg.startswith("data.aux_streams.ocean: time_averaging: mean needs regular")
    assert "records 1 and 2 (2005-02-01T00:00:00 .. 2005-04-01T00:00:00) is 59 days" in msg
    assert "month index +2" in msg
    assert ("valid: only the records on one side of this interval, or the windows declared with "
            "time_stamp and time_window (with data.fill_gaps: true where a record is missing)") in msg
    path = _cf_file(tmp_path / "gap.nc", {"PhyChl": _field(3), "DiaChl": _field(3, seed=1)},
                    [0, 31, 90], units="days since 2005-01-01 00:00:00")
    with pytest.raises(ValueError, match="no record covers 2005-02-01T00:00:00"):
        _open(cf_spec([path], {"chl": ("PhyChl", "DiaChl")}, time_stamp="end",
                      time_window="calendar_month"))
    days = [0, 31, 59, 90, 120]                       # 1 Jan .. 1 May 2005
    path = _cf_file(tmp_path / "full.nc", {"PhyChl": _field(5)}, days,
                    units="days since 2005-01-01 00:00:00")
    spec = cf_spec([path], {"chl": "PhyChl"}, time_stamp="end", time_window="calendar_month")
    ds, _ = _open(spec)
    ax = st.place_stream("ocean", spec, source_vars(ds)[0], ORIGIN, "standard")
    centres = [_d(2004, 12, 16, 12), _d(2005, 1, 16, 12), _d(2005, 2, 15),
               _d(2005, 3, 16, 12), _d(2005, 4, 16)]
    np.testing.assert_array_equal(ax.seconds, _num(centres))
    assert ax.seconds[2] - ax.seconds[1] == 29.5 * DAY        # half of January + half of Feb
    full = _monthly([(2005, m, 1) for m in range(1, 6)])
    text = st.check_mean_stamps(full.source_seconds, full.months, full.source_labels,
                                np.arange(5), name="ocean", n_records=5)
    assert "time_stamp" in text and "time_window: calendar_month" in text
    daily = st.place_stream(
        "ocean", _spec(time_averaging="mean"),
        _sv([_d(2005, 1, 1) + timedelta(days=k) for k in range(40)]), ORIGIN, "standard")
    assert st.check_mean_stamps(daily.source_seconds, daily.months, daily.source_labels,
                                np.arange(40), name="ocean", n_records=40) is None
    yearly = _monthly([(y, 1, 1) for y in range(2003, 2008)])   # 2004 is 366 days
    text = st.check_mean_stamps(yearly.source_seconds, yearly.months, yearly.source_labels,
                                np.arange(5), name="ocean", n_records=5)
    assert "calendar_year" in text
    assert st.check_mean_stamps(gap.source_seconds, gap.months, gap.source_labels,
                                np.array([0]), name="ocean", n_records=3) is not None
    two = _monthly([(2005, 1, 1), (2005, 3, 1)])
    with pytest.raises(ValueError, match="is 59 days"):
        st.check_mean_stamps(two.source_seconds, two.months, two.source_labels,
                             np.array([0]), name="ocean", n_records=2)


# ---------------------------------------------------------------------------
# 9., 10., 17. cadence on the source stamps
# ---------------------------------------------------------------------------

def test_cadence_on_source_stamps():
    """Two-hourly means with one record missing: source intervals 2, 4, 2 h (placed
    2, 3, 3 h); a limit of 3 h refuses naming the 4-h interval and its source stamps; a
    regular 2-h series warns (above 1 h) and passes; 4 h refused; 1 h passes; 3 h + 30 s
    passes (the 60 s tolerance).  Mutants: the cadence on the placed axis -> red; the
    60 s tolerance dropped -> red."""
    stamps = [_d(2005, 1, 1, h) for h in (2, 4, 8, 10)]
    ax = st.place_stream("ocean", _spec(time_averaging="mean"), _sv(stamps), ORIGIN, "standard")
    np.testing.assert_array_equal(np.diff(ax.seconds), [2 * H, 3 * H, 3 * H])
    np.testing.assert_array_equal(np.diff(ax.source_seconds), [2 * H, 4 * H, 2 * H])
    kw = dict(max_interval_s=10800.0, warn_interval_s=3600.0, name="ocean", role="swr")
    with pytest.raises(ValueError) as exc:
        st.check_cadence(ax.source_seconds, ax.source_labels, np.arange(4), n_records=4, **kw)
    msg = str(exc.value)
    assert ("records 1 and 2 (2005-01-01T04:00:00 .. 2005-01-01T08:00:00) is 4 h (14400 s)"
            in msg)
    assert msg.startswith("data.aux_streams.ocean: role swr: ")

    def series(step):
        return np.arange(6, dtype=np.float64) * step

    labels = tuple(f"r{k}" for k in range(6))
    text = st.check_cadence(series(2 * H), labels, np.arange(6), n_records=6, **kw)
    assert text is not None and "is 2 h (7200 s)" in text
    with pytest.raises(ValueError):
        st.check_cadence(series(4 * H), labels, np.arange(6), n_records=6, **kw)
    assert st.check_cadence(series(H), labels, np.arange(6), n_records=6, **kw) is None
    assert st.check_cadence(series(3 * H + 30.0), labels, np.arange(6), n_records=6,
                            max_interval_s=10800.0, warn_interval_s=None, name="ocean",
                            role="swr") is None
    assert st.check_cadence(series(9 * H), labels, np.arange(6), n_records=6,
                            max_interval_s=None, warn_interval_s=None, name="o",
                            role="r") is None


def test_one_record_range():
    """A one-step run starting on the centre of an hourly ``swr`` record (``time_stamp:
    end``, ``time_window: 1 h``): its range is one record, checked on the adjacent 1-h
    intervals and accepted; the same on a 4-hourly archive (``time_window: 4 h``) refused
    naming the adjacent 4-h interval; a single-record stream with a limit refused.
    Mutant: a one-record range refused outright -> red."""
    def axis(step_h):
        ends = [_d(2005, 1, 1, step_h * (k + 1)) for k in range(4)]
        cents = [_d(2005, 1, 1, step_h * k) + (e - _d(2005, 1, 1, step_h * k)) / 2
                 for k, e in enumerate(ends)]
        spec = _spec(time_stamp="end", time_window=f"{step_h} h")
        return st.place_stream("ocean", spec, _sv(ends, cents), ORIGIN, "standard")

    kw = dict(max_interval_s=10800.0, warn_interval_s=None, name="atmos", role="swr")
    for step_h, ok in ((1, True), (4, False)):
        ax = axis(step_h)
        t0 = ax.seconds[1]
        steps = np.array([[t0, 600.0]])
        times = st.planned_sample_times(steps, (0.0,), passive=True, active=False,
                                        plan_end=False, time_dir=1.0)
        rng = st.cadence_range(ax, times, st.stream_band(600.0), mean=False)
        assert rng.tolist() == [1]
        if ok:
            assert st.check_cadence(ax.source_seconds, ax.source_labels, rng, n_records=4,
                                    **kw) is None
        else:
            with pytest.raises(ValueError, match=r"records 0 and 1 .* is 4 h"):
                st.check_cadence(ax.source_seconds, ax.source_labels, rng, n_records=4, **kw)
    with pytest.raises(ValueError) as exc:
        st.check_cadence(np.array([0.0]), ("r0",), np.array([0]), n_records=1, **kw)
    assert str(exc.value) == ("data.aux_streams.atmos: the cadence of stream atmos cannot be "
                              "established: it has one record")


def test_cadence_on_calendar_window_source_stamps():
    """Monthly means January to April 2005 stamped at the window start (``time_stamp:
    start``, ``time_window: calendar_month``): a 30-day limit refuses naming the SOURCE
    stamps 2005-01-01T00:00:00 and 2005-02-01T00:00:00 (31 d; the placed centres are
    29.5 d apart there); a 31-day limit accepts.  Mutant: the cadence on the placed
    centres -> red (it names the March-April centres, 30.5 d)."""
    starts = [_d(2005, m, 1) for m in range(1, 5)]
    cents = [_d(2005, 1, 16, 12), _d(2005, 2, 15), _d(2005, 3, 16, 12), _d(2005, 4, 16)]
    ax = st.place_stream("ocean", _spec(time_stamp="start", time_window="calendar_month"),
                         _sv(starts, cents), ORIGIN, "standard")
    np.testing.assert_array_equal(ax.seconds, _num(cents))
    kw = dict(warn_interval_s=None, name="ocean", role="chl", n_records=4)
    with pytest.raises(ValueError) as exc:
        st.check_cadence(ax.source_seconds, ax.source_labels, np.arange(4),
                         max_interval_s=2592000.0, **kw)
    assert ("records 0 and 1 (2005-01-01T00:00:00 .. 2005-02-01T00:00:00) is 31 days"
            in str(exc.value))
    assert st.check_cadence(ax.source_seconds, ax.source_labels, np.arange(4),
                            max_interval_s=2678400.0, **kw) is None


# ---------------------------------------------------------------------------
# 11. not increasing
# ---------------------------------------------------------------------------

def test_not_increasing_refused():
    """Placed instants that do not increase are refused, naming the records.  Mutant: the
    check dropped -> red."""
    stamps = [_d(2005, 1, 1, 0), _d(2005, 1, 1, 2), _d(2005, 1, 1, 1)]
    with pytest.raises(ValueError, match="not strictly increasing.*records 1 and 2"):
        st.place_stream("ocean", _spec(), _sv(stamps), ORIGIN, "standard")


# ---------------------------------------------------------------------------
# configured runs: a module that reads stream fields
# ---------------------------------------------------------------------------

def _count_missing(missing, ok):
    """``missing + 1`` where the sample is missing (an update_state kernel)."""
    return missing + ops.select(ok > 0.5, 0.0, 1.0)


def _count_missing2(missing, ok, ok2):
    """``missing + 1`` where either sample is missing (an update_state kernel)."""
    return missing + ops.select(ok > 0.5, ops.select(ok2 > 0.5, 0.0, 1.0), 1.0)


class StreamProbe:
    """A module reading passive stream fields (settings: ``stream``, None for none;
    ``fields``: ``[{var, level, units, max, warn}]``; ``notes``; ``metadata``); its
    preflight records ``context.stream_fields`` in ``SEEN``."""
    name = "stream_probe"
    version = "1.0"
    module_id = 95
    SEEN: list = []

    def __init__(self, settings):
        self.s = settings

    @classmethod
    def parse_config(cls, raw):
        raw = dict(raw or {})
        return cls({"stream": raw.get("stream", "ocean"),
                    "fields": [dict(f) for f in raw.get("fields", [{"var": "chl"}])],
                    "notes": [str(x) for x in raw.get("notes", [])],
                    "metadata": dict(raw.get("metadata", {}))})

    def canonical_config(self):
        return dict(self.s)

    def _fields(self):
        return self.s["fields"] if self.s["stream"] else []

    def properties(self):
        from kelp.api import PropertySpec
        if not self._fields():
            return ()
        return (PropertySpec("stream_probe_missing", "int32", initial=0, scope="trajectory"),)

    def required_fields(self):
        from kelp.api import FieldRequirement
        return tuple(FieldRequirement(f.get("stream", self.s["stream"]), f["var"],
                                      "passive_step",
                                      level=f.get("level"), units=f.get("units"),
                                      max_interval_s=f.get("max"), warn_interval_s=f.get("warn"))
                     for f in self._fields())

    def resources(self):
        from kelp.api import Resources
        return Resources()

    def backward_policy(self):
        from kelp.api import BackwardPolicy
        return BackwardPolicy.ALLOW

    def rng_streams(self):
        return {}

    def kernels(self):
        from kelp.api import KernelSpec
        fields = self._fields()
        if not fields:
            return ()
        oks = tuple(f"field_ok.{f['var']}" for f in fields)
        fn = _count_missing if len(oks) == 1 else _count_missing2
        return (KernelSpec("update_state", fn, ("stream_probe_missing",) + oks,
                           ("stream_probe_missing",)),)

    def preflight(self, context):
        from kelp.api import Preflight
        StreamProbe.SEEN.append(dict(context.stream_fields))
        StreamProbe.SEEN.append(context.stream_field("ocean", "chl"))
        return Preflight(notes=tuple(self.s["notes"]), metadata=self.s["metadata"])

    def attributes(self, preflight, run):
        return {f"stream_probe_{k}": v for k, v in preflight.metadata.items()}


@pytest.fixture
def probe(monkeypatch):
    from kelp.engine import registry
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(StreamProbe)
    StreamProbe.SEEN = []
    return StreamProbe


def _cf_stream(path, fields, hours, *, depth=None, units=None, depth_coord=True,
               t_units="hours since 2005-01-01 00:00:00", calendar="standard"):
    """A cf_latlon file: ``fields`` ``{name: 2 or 3}`` (3: on ``(time, depth, lat, lon)``)."""
    lat, lon = np.array([60.0, 70.0, 80.0]), np.array([-10.0, 0.0, 10.0, 20.0])
    nt = len(hours)
    nz = 0 if depth is None else len(depth)
    rng = np.random.default_rng(3)
    vars_ = {}
    for name, nd in fields.items():
        if nd == 3:
            vars_[name] = (("time", "depth", "lat", "lon"), rng.uniform(0, 1, (nt, nz, 3, 4)),
                           {"units": (units or {}).get(name, "mg m-3")})
        else:
            vars_[name] = (("time", "lat", "lon"), rng.uniform(0, 1, (nt, 3, 4)),
                           {"units": (units or {}).get(name, "W m-2")})
    coords = {"time": ("time", np.asarray(hours, dtype=np.float64),
                       {"units": t_units, "calendar": calendar}),
              "lat": ("lat", lat, {"units": "degrees_north"}),
              "lon": ("lon", lon, {"units": "degrees_east"})}
    if nz and depth_coord:
        coords["depth"] = ("depth", np.asarray(depth, dtype=np.float64), {"units": "m"})
    xr.Dataset(vars_, coords=coords).to_netcdf(path)
    return str(path)


def _run_refused(cfg_path, match):
    """``run_tracking`` refuses the configuration before any output file exists."""
    import kelp.tracking as tr
    from kelp.core.config import load_config
    cfg = load_config(str(cfg_path))
    out = Path(cfg.data.output_path)
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=match):
            tr.run_tracking(cfg)
    assert not out.exists()
    assert not list(out.parent.glob(out.stem + "*"))
    return out


def _info(cfg_path, capsys):
    from kelp.cli.main import main
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = main(["info", str(cfg_path)])
    out = capsys.readouterr()
    return rc, out.out, out.err


def _stream_yaml(path, variables, **kw):
    s = {"reader": kw.pop("reader", "cf_latlon"), "path": str(path), "variables": variables}
    if not any(k in kw for k in ("time_averaging", "time_stamp")):
        kw["time_averaging"] = "instant"
    s.update(kw)
    return s


def test_staggered_realization_outside_refused(tmp_path, probe):
    """Two realizations ``run_interval = 6`` records apart: a stream covering realization 0
    only is refused naming realization 1, before any output; covering both, the preflight
    passes.  Mutant: coverage checked for the first realization only -> red."""
    mp, data, seeds = _primary(tmp_path, 24)
    short = _cf_stream(tmp_path / "short.nc", {"PhyChl": 2}, list(range(6)))
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"n_steps": 4, "num_runs": 2, "run_interval": 6},
                streams={"ocean": _stream_yaml(short, {"chl": "PhyChl"})},
                modules={"stream_probe": {}})
    _run_refused(cfg, r"data.aux_streams.ocean \(realization 1\): the stream ocean does not "
                      r"cover the run")


def test_grid_refusals_latlon(tmp_path, probe):
    """On a latitude-longitude stream, before any output: a 3-D variable read without
    ``level: top`` (full 3-D sampling), and ``level: top`` on a variable whose vertical
    dimension has no numeric coordinate.  Mutant: the grid checks dropped from the
    preflight -> red (no refusal before the output is written)."""
    mp, data, seeds = _primary(tmp_path, 12)
    f3 = _cf_stream(tmp_path / "s3.nc", {"PhyChl": 3}, list(range(12)), depth=[0.0, 10.0])
    base = dict(numerics={"integrator": "euler"}, time={"n_steps": 3})
    cfg = _yaml(tmp_path, mp, data, seeds, **base,
                streams={"ocean": _stream_yaml(f3, {"chl": "PhyChl"})},
                modules={"stream_probe": {}})
    _run_refused(cfg, "PhyChl: full 3-D sampling on a latitude-longitude stream is refused")
    fn = _cf_stream(tmp_path / "sn.nc", {"PhyChl": 3}, list(range(12)), depth=[0.0, 10.0],
                    depth_coord=False)
    cfg = _yaml(tmp_path, mp, data, seeds, **base,
                streams={"ocean": _stream_yaml(fn, {"chl": "PhyChl"})},
                modules={"stream_probe": {"fields": [{"var": "chl", "level": "top"}]}})
    _run_refused(cfg, "PhyChl: cannot tell the top level")


def _fesom2_stream(path, mesh_nodes, fields, n_rec, *, epoch=ORIGIN, first=0, times=None):
    """A FESOM2 node file: ``fields`` ``{name: (vertical dim or None, size)}``, hourly
    from hour ``first`` of the epoch (or at ``times``, seconds since ``epoch``)."""
    vars_ = {}
    for name, (vdim, size) in fields.items():
        if vdim is None:
            vars_[name] = (("time", "nod2"), np.ones((n_rec, mesh_nodes)), {"units": "mg m-3"})
        else:
            vars_[name] = (("time", vdim, "nod2"), np.ones((n_rec, size, mesh_nodes)),
                           {"units": "mg m-3"})
    if times is None:
        times = (np.arange(n_rec) + first) * H
    xr.Dataset(vars_, coords={"time": ("time", np.asarray(times, dtype=np.float64),
                                       {"units": epoch, "calendar": "standard"})}
               ).to_netcdf(path)
    return str(path)


def test_grid_refusal_sigma_layer_2d(tmp_path, probe):
    """A 2-D run with ``mode.sigma_layer`` outside the levels of a 3-D stream variable read
    without ``level``: refused before any output; inside them, the preflight passes.
    Mutant: the check dropped -> red (no refusal before the output is written)."""
    from kelp.core.config import load_config
    from kelp.readers import get_reader
    mp, data, seeds = _primary(tmp_path, 12)
    n_nodes = get_reader("fesom2").load_mesh(load_config(str(_yaml(
        tmp_path, mp, data, seeds))).mesh).n_nodes
    f = _fesom2_stream(tmp_path / "chl.nc", n_nodes, {"PhyChl": ("nz1", 3)}, 12)
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"n_steps": 3}, mode={"sigma_layer": 5},
                streams={"ocean": _stream_yaml(f, {"chl": "PhyChl"}, reader="fesom2")},
                modules={"stream_probe": {}})
    _run_refused(cfg, r"PhyChl: mode.sigma_layer 5 is outside its 3 levels")


def _with(cfg, streams, modules):
    """``cfg`` (an AppConfig) with the raw ``data.aux_streams`` and ``modules`` sections."""
    from kelp.core.config import parse_aux_streams
    cfg.data.aux_streams = parse_aux_streams(streams, None)
    cfg.modules = modules
    return cfg


def _refused_cfg(cfg, match):
    import kelp.tracking as tr
    out = Path(cfg.data.output_path)
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match=match):
            tr.run_tracking(cfg)
    assert not out.exists()
    assert not list(out.parent.glob(out.stem + "*"))


def test_grid_refusal_list_layouts_3d(tmp_path, probe):
    """A 3-D FESOM2 run reading a list role whose members lie on different vertical
    layouts (``PhyChl`` on the ``K - 1`` layers, ``DiaChl`` on the ``K`` interfaces):
    refused before any output.  Mutant: the check dropped -> red (no refusal before the
    output is written)."""
    from tests import test_uv_vertical_elements_run as elem_run
    env = elem_run._env(tmp_path / "env")
    mesh = elem_run._load_mesh(env[0])
    f = _fesom2_stream(tmp_path / "chl.nc", mesh.n_nodes,
                       {"PhyChl": ("nz1", elem_run.K - 1), "DiaChl": ("nz", elem_run.K)}, 8,
                       epoch="seconds since 1958-01-01 00:00:00",
                       times=83700.0 + 86400.0 * np.arange(8))   # the primary's own records
    cfg = _with(elem_run._cfg(env, n_steps=2),
                {"ocean": _stream_yaml(f, {"chl": ["PhyChl", "DiaChl"]}, reader="fesom2")},
                {"stream_probe": {}})
    _refused_cfg(cfg, r"the variables of role chl lie on different vertical layouts "
                      r"\(PhyChl: layer, DiaChl: interface\)")


def test_grid_refusal_healpix_last_plane(tmp_path, probe):
    """A 3-D HEALPix run reading a stream variable stored on ``K`` levels whose last plane
    holds data: refused before any output (the preflight reads the first record in full
    depth); with the last plane empty the preflight passes.  Mutant: the preflight read
    dropped -> red (the loop's first read refuses after the output is open)."""
    pytest.importorskip("healpy")
    from tests import test_healpix_vertical_axes as hv
    store = hv._vstore(tmp_path / "p.nc", pad=False)

    def fill(ds):
        a = ds["avg_thetao"].values.copy()
        a[:, -1, :] = 280.0
        ds["avg_thetao"] = (ds["avg_thetao"].dims, a)
        return ds

    bad = hv._vstore(tmp_path / "s_bad.nc", pad=True, layer_dim="level_s", edit=fill)
    cfg = _with(hv._cfg(tmp_path, store, "bad", sample=()),
                {"ocean": _stream_yaml(bad, {"chl": "avg_thetao"}, reader="healpix")},
                {"stream_probe": {}})
    _refused_cfg(cfg, r"data.aux_streams.ocean: healpix reader: 'avg_thetao' has K = 6 entries "
                      r"on 'level_s' and its last level carries data")


# ---------------------------------------------------------------------------
# 13., 18. kelp info and the preflight seam
# ---------------------------------------------------------------------------

#: ``kelp info`` of a 3-D FESOM2 run with the buoyancy module and no stream, as the
#: version before the auxiliary streams printed it (paths and timings normalised)
INFO_WITHOUT_STREAMS = (
    'Config: <tmp>/config.yaml\n'
    '  Mesh type: fesom2\n'
    '  Mesh path: <tmp>/env/fesom.mesh.diag.nc\n'
    '  Data path: <tmp>/env/data\n'
    '  Reading mesh from fesom.mesh.diag.nc ...\n'
    '    81 nodes  (<s>)\n'
    '    128 elements  (<s>)\n'
    '    node_to_elems precomputed (max_conn=6)  (<s>)\n'
    '    element areas: from file (elem_area)\n'
    '    element bottoms: from file (nlevels)\n'
    '    Computing element centres ...\n'
    '    done  (<s>)\n'
    '    Building spatial index for 81 nodes ...\n'
    '    Spatial index ready  (<s>)\n'
    '  Mesh stats:\n'
    '    nodes:    81\n'
    '    elements: 128\n'
    '    sigma:    5 interfaces (zlevel)\n'
    '    grid hash: cell 0.4444 deg by occupancy/exact (legacy 0.4444): window median 24 / p95 36 nodes (legacy 24 / 36), empty 0.0 %, widening 0.0 % (legacy 0.0 %), scan cost 53 vs 53 nodes/query, far_rows 4, 128 centres — keep the legacy cell: the cheapest eligible candidate 0.1571 deg predicts only 1.62x (< 2.75x) on the scan cost (32.8 vs 53.1 nodes/query)\n'
    '  Time range: 8 steps\n'
    '    1958-01-01T23:15:00.000000000  →  1958-01-08T23:15:00.000000000\n'
    '  Modules:           buoyancy\n'
    '    buoyancy 1 (id 32)\n'
    '      properties:    w_sink float64 initial 0.0\n'
    '      output:        w_sink\n'
    '      writes:        extras.w_sink, velocity.vertical\n'
    '      reads:         none\n'
    '      backward:      allow\n'
    '      capability:    allowed (row default)\n'
    '  Column step:       N_sub 1, dt_sub 86400 s, 1 vertical velocity term\n'
    "  warning: modules.buoyancy: the outer-step guard 'layer crossing' (c_w·Δz_min / max|w_sink| = 0.5·10 m / 0.001 m/s; the depth stays right in a longer step, but the current of the whole step is taken near the depth where it starts, so a particle that crosses several layers misses the change of the current over them) needs |dt| <= 5000 s; the run's dt is 86400 s; dt = 4800 s with numerics.temporal_interp: true satisfies it and fits the records (more sub-steps do not help); a second run with half the present step shows whether the result needs it\n"
    "  Attributes:        column_n_sub = 1, column_dt_sub_s = 86400, buoyancy_surface_outcome = 'clamp_alive', buoyancy_bed_outcome = 'clamp_alive', buoyancy_w_sink_source = 'constant', buoyancy_w_sink_params = (0.001), buoyancy_n_sub = 1, buoyancy_dt_sub_s = 86400, buoyancy_guard_layer_fraction = 0.5, buoyancy_dz_min_m = 10\n"
    '  Driver folder:     <gen>\n'
)


def _norm(text, tmp_path):
    import os
    text = text.replace(str(tmp_path), "<tmp>")
    gen = os.environ.get("KELP_GENERATED_DIR")
    if gen:
        text = text.replace(gen, "<gen>")
    return re.sub(r"\(\d+\.\d+s\)", "(<s>)", text)


def test_info_without_streams_unchanged(tmp_path, capsys, monkeypatch):
    """``kelp info`` of a run with a module and no stream prints, byte for byte, what the
    version before the auxiliary streams printed (a stored literal), but for the ``Velocity:``,
    ``Seeds:`` and ``Run:`` lines, which it did not have, and the text of the guard.  Mutant: the
    stream block printed without streams (its header always) -> red."""
    import yaml
    from tests import test_uv_vertical_elements_run as elem_run
    work = tmp_path
    gen = tmp_path / "gen"
    monkeypatch.setenv("KELP_GENERATED_DIR", str(gen))
    mesh_path, data = elem_run._env(work / "env")
    seeds = work / "seeds.dat"
    seeds.write_text("".join(f"{lo} {la} {z}\n" for lo, la, z in elem_run.SEEDS))
    doc = {"mesh": {"type": "fesom2", "meshpath": str(mesh_path)},
           "data": {"ncinput": str(data), "inicloud": str(seeds),
                    "output_path": str(work / "out.nc"), "time_averaging": "instant"},
           "mode": {"Fdrift2D": False, "Fdrift3D": True, "var_u": "u", "var_v": "v",
                    "var_w": "w", "var_eta": "ssh", "uv_vertical": "linear"},
           "numerics": {"dt": 86400.0, "integrator": "euler", "uv_interp": "leastsq",
                        "w_interp": "barycentric"},
           "time": {"start_time_idx": 0, "n_steps": 3},
           "modules": {"buoyancy": {"w_sink": {"source": "constant", "value": 1.0e-3},
                                    "surface_outcome": "clamp_alive",
                                    "bed_outcome": "clamp_alive"}}}
    cfg = work / "config.yaml"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    rc, out, _err = _info(cfg, capsys)
    assert rc == 0
    new_lines = [ln for ln in out.splitlines(True) if ln.startswith(("  Velocity:", "  Seeds:"))]
    assert len(new_lines) == 2
    run_line = ("  Run:               1958-01-01 23:15:00 -> 1958-01-04 23:15:00, 3 steps; "
                "records at their stamps (instant)\n")
    assert out.count(run_line) == 1
    for line in (*new_lines, run_line):
        out = out.replace(line, "")
    got = _norm(out.replace(str(gen), "<gen>"), tmp_path)
    assert got == "".join(INFO_WITHOUT_STREAMS)


def _two_streams(tmp_path):
    """A 2-D FESOM2 run (hourly records, Euler, 5 steps from record 1) with an atmospheric
    ``cf_latlon`` stream (``swr``, hourly end-stamped means, ``time_stamp: end``,
    ``time_window: 1 h``) and a ``fesom2`` stream (``chl = PhyChl + DiaChl``, hourly
    means, ``time_averaging: mean``)."""
    from kelp.core.config import load_config
    from kelp.readers import get_reader
    mp, data, seeds = _primary(tmp_path, 48)
    n_nodes = get_reader("fesom2").load_mesh(load_config(str(_yaml(
        tmp_path, mp, data, seeds, out="probe.nc"))).mesh).n_nodes
    swr = _cf_stream(tmp_path / "swr.nc", {"avg_snswrf": 2}, list(range(1, 49)),
                     units={"avg_snswrf": "W m**-2"})
    bgc = _fesom2_stream(tmp_path / "bgc.nc", n_nodes, {"PhyChl": (None, 0),
                                                       "DiaChl": (None, 0)}, 48, first=1)
    streams = {
        "atmos": _stream_yaml(swr, {"swr": "avg_snswrf"}, time_stamp="end", time_window="1 h"),
        "bgc": _stream_yaml(bgc, {"chl": ["PhyChl", "DiaChl"]}, reader="fesom2",
                            time_averaging="mean")}
    modules = {"stream_probe": {"stream": "atmos", "fields": [
        {"var": "swr", "units": "W m-2"},
        {"stream": "bgc", "var": "chl", "units": "mg m-3", "max": 10800.0}]}}
    return _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                 time={"start_time_idx": 1, "n_steps": 5}, streams=streams, modules=modules)


def test_info_block(tmp_path, capsys, probe):
    """``kelp info`` with a ``cf_latlon`` and a ``fesom2`` stream prints the block: the
    reader and files, the grid, the clock with the first and last placed instants and the
    interval, the calendar line, the coverage verdict, the variables with the units and
    their source and the field kinds, the resident records and bytes.  Mutants: the block
    not printed -> red; the placed instants of the mean stream without the midpoint shift
    -> red."""
    cfg = _two_streams(tmp_path)
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    lines = out.splitlines()
    k = lines.index("Auxiliary streams (data.aux_streams):")
    iso = lambda t: t.isoformat()                                   # noqa: E731
    first, last = _d(2005, 1, 1, 0, 30), _d(2005, 1, 2, 23, 30)
    a_from, a_to = iso(_d(2005, 1, 1, 1)), iso(_d(2005, 1, 1, 5))
    assert lines[k + 1:k + 15] == [
        "  atmos: cf_latlon, swr.nc (1 file)",
        "    grid:      4 x 3 latitude-longitude",
        f"    clock:     time_stamp: end, time_window: 1 h; 48 records, {iso(first)} .. "
        f"{iso(last)}, 3600 s",
        "    calendar:  standard (the run's)",
        f"    coverage:  covered: the run samples it at {a_from} .. {a_to}",
        "    variables: swr <- avg_snswrf [W m**-2, units attribute], passive_step "
        "(stream_probe)",
        "    resident:  up to 2 records, 0.0 MB",
        "  bgc: fesom2, bgc.nc (1 file)",
        "    grid:      the run mesh (25 nodes)",
        f"    clock:     time_averaging: mean; 48 records, {iso(first)} .. {iso(last)}, "
        "3600 s",
        "    calendar:  standard (the run's)",
        f"    coverage:  covered: the run samples it at {a_from} .. {a_to}",
        "    variables: chl <- PhyChl + DiaChl [mg m-3, units attribute], passive_step "
        "(stream_probe)",
        "    resident:  up to 2 records, 0.0 MB"]


def test_stream_field_infos(tmp_path, capsys, probe):
    """A stream with ``chl: [PhyChl, DiaChl]`` (3-D, read at its top level) and ``swr``
    (2-D): a module preflight receives ``(("PhyChl", "DiaChl"), "mg m-3", has_depth=True)``
    and ``(("avg_snswrf",), "W m-2", False)`` through ``context.stream_fields`` and
    ``context.stream_field("ocean", "chl")``; its ``Preflight.notes`` line is printed after
    its guard lines and ``metadata["k"]`` is read back in ``attributes``.  A run without
    streams gives ``stream_fields == {}`` and no stream lines.  Mutant: the streams resolved
    after the module preflight (no ``stream_fields`` in its context) -> red."""
    from kelp.api.preflight import StreamFieldInfo
    mp, data, seeds = _primary(tmp_path, 12)
    f = tmp_path / "ocean.nc"
    lat, lon = np.array([60.0, 70.0, 80.0]), np.array([-10.0, 0.0, 10.0, 20.0])
    xr.Dataset(
        {"PhyChl": (("time", "depth", "lat", "lon"), np.ones((12, 2, 3, 4)), {"units": "mg m-3"}),
         "DiaChl": (("time", "depth", "lat", "lon"), np.ones((12, 2, 3, 4)),
                    {"units": "mg m-3"}),
         "avg_snswrf": (("time", "lat", "lon"), np.ones((12, 3, 4)), {"units": "W m-2"})},
        coords={"time": ("time", np.arange(12.0), {"units": "hours since 2005-01-01 00:00:00",
                                                    "calendar": "standard"}),
                "depth": ("depth", [0.5, 10.0]),
                "lat": ("lat", lat, {"units": "degrees_north"}),
                "lon": ("lon", lon, {"units": "degrees_east"})}
    ).to_netcdf(f)
    streams = {"ocean": _stream_yaml(f, {"chl": ["PhyChl", "DiaChl"], "swr": "avg_snswrf"})}
    modules = {"stream_probe": {"fields": [{"var": "chl", "level": "top", "units": "mg m-3"},
                                           {"var": "swr", "units": "W m-2"}],
                                "notes": ["x"], "metadata": {"k": "v"}}}
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"n_steps": 3}, streams=streams, modules=modules)
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    chl = StreamFieldInfo("ocean", "chl", ("PhyChl", "DiaChl"), "mg m-3", True)
    swr = StreamFieldInfo("ocean", "swr", ("avg_snswrf",), "W m-2", False)
    assert StreamProbe.SEEN[0] == {("ocean", "chl"): chl, ("ocean", "swr"): swr}
    assert StreamProbe.SEEN[1] == chl
    # the plan's format: the head padded to 19 characters (one space after a longer name)
    assert "  modules.stream_probe: x\n" in out
    assert "stream_probe_k = 'v'" in out
    StreamProbe.SEEN = []
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"n_steps": 3}, modules={"stream_probe": {"stream": None}})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    assert StreamProbe.SEEN == [{}, None]
    assert "Auxiliary streams" not in out and "modules.stream_probe:" not in out


def test_info_refusal_line(tmp_path, capsys, probe):
    """A stream refusal in ``kelp info`` prints ``error: data.aux_streams.<name>: ...`` (no
    ``modules:`` head) and exits 1, as the run refuses it; a staggered realization covered
    by the stream passes.  Mutant: the stream refusal printed under ``error: modules:`` ->
    red."""
    mp, data, seeds = _primary(tmp_path, 24)
    short = _cf_stream(tmp_path / "short.nc", {"PhyChl": 2}, list(range(6)))
    whole = _cf_stream(tmp_path / "whole.nc", {"PhyChl": 2}, list(range(24)))
    for path, rc_want in ((short, 1), (whole, 0)):
        cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                    time={"n_steps": 4, "num_runs": 2, "run_interval": 6},
                    streams={"ocean": _stream_yaml(path, {"chl": "PhyChl"})},
                    modules={"stream_probe": {}})
        rc, out, err = _info(cfg, capsys)
        assert rc == rc_want, (out, err)
        if rc_want:
            assert err.startswith("error: data.aux_streams.ocean (realization 1): the stream "
                                  "ocean does not cover the run"), err
        else:
            assert "over 2 realizations" in out


def test_info_step_grid_before_coverage(tmp_path, capsys, probe):
    """An RK4 run on hourly records with ``dt: 1700`` and a stream: ``kelp info`` refuses
    it with the run's step-grid message and exit 1, before the stream block reports a
    coverage, as ``run_tracking`` refuses it before any output.  The same run without
    streams and modules is refused with the same message.  Mutant: ``kelp info`` checks
    the step grid only for a masked primary field -> red (exit 0, ``coverage: covered``)."""
    mp, data, seeds = _primary(tmp_path, 24)
    f = _cf_stream(tmp_path / "s.nc", {"PhyChl": 2}, list(range(24)))
    msg = "numerics.dt = 1700 s does not land on the records"
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"dt": 1700.0},
                time={"n_steps": 4},
                streams={"ocean": _stream_yaml(f, {"chl": "PhyChl"})},
                modules={"stream_probe": {}})
    rc, out, err = _info(cfg, capsys)
    assert rc == 1, (out, err)
    assert err.startswith(f"error: {msg}"), err
    assert "coverage:" not in out, out
    _run_refused(cfg, re.escape(msg))
    (tmp_path / "base").mkdir()
    base = _yaml(tmp_path / "base", mp, data, seeds, numerics={"dt": 1700.0},
                 time={"n_steps": 4})
    rc, out, err = _info(base, capsys)
    assert rc == 1, (out, err)
    assert err.startswith(f"error: {msg}"), err


def test_colliding_stream_names_no_output(tmp_path, capsys, probe):
    """A run reading streams ``cue`` and ``cue_time`` (whose attributes would both be
    named ``aux_stream_cue_time``) is refused when the configuration is read, naming both
    streams: no trajectory store is written, and ``kelp info`` exits 1 with the same
    message.  Mutant: the parsing check dropped -> red (the run writes a store whose
    ``aux_stream_cue_time`` holds one of the two values)."""
    from kelp.core.config import load_config
    mp, data, seeds = _primary(tmp_path, 12)
    f = _cf_stream(tmp_path / "s.nc", {"PhyChl": 2, "PAR": 2}, list(range(12)))
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"n_steps": 3},
                streams={"cue": _stream_yaml(f, {"chl": "PhyChl"}),
                         "cue_time": _stream_yaml(f, {"par": "PAR"})},
                modules={"stream_probe": {"stream": "cue", "fields": [
                    {"var": "chl"}, {"stream": "cue_time", "var": "par"}]}})
    msg = ("data.aux_streams.cue_time: the stream names cue and cue_time collide: the "
           "trajectory attribute aux_stream_cue_time would hold both the settings of "
           "cue_time and the clock of cue; rename one of them")
    out = tmp_path / "out.nc"
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError) as exc:
            import kelp.tracking as tr
            tr.run_tracking(load_config(str(cfg)))
    assert str(exc.value) == msg
    assert not out.exists() and not list(tmp_path.glob("out*"))
    rc, _out, err = _info(cfg, capsys)
    assert rc == 1 and msg in err, err


def test_sigma_layer_inside_and_healpix_empty_plane_pass(tmp_path, capsys, probe):
    """The counterparts of two handoff refusals pass the preflight: ``mode.sigma_layer``
    inside the stream variable's levels (``kelp info``), and a HEALPix ``K``-level stream
    variable whose last plane is empty (``resolve_streams``)."""
    from kelp.core.config import load_config
    from kelp.readers import get_reader
    mp, data, seeds = _primary(tmp_path, 12)
    n_nodes = get_reader("fesom2").load_mesh(load_config(str(_yaml(
        tmp_path, mp, data, seeds))).mesh).n_nodes
    f = _fesom2_stream(tmp_path / "chl.nc", n_nodes, {"PhyChl": ("nz1", 3)}, 12)
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"n_steps": 3}, mode={"sigma_layer": 2},
                streams={"ocean": _stream_yaml(f, {"chl": "PhyChl"}, reader="fesom2")},
                modules={"stream_probe": {}})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    pytest.importorskip("healpy")
    from kelp.engine.registry import resolve_config
    from tests import test_healpix_vertical_axes as hv
    store = hv._vstore(tmp_path / "p.nc", pad=False)
    good = hv._vstore(tmp_path / "s_good.nc", pad=True, layer_dim="level_s")
    cfg = _with(hv._cfg(tmp_path, store, "good", sample=()),
                {"ocean": _stream_yaml(good, {"chl": "avg_thetao"}, reader="healpix")},
                {"stream_probe": {}})
    mesh = hv._mesh(store, cfg.mode)
    ds = hv._open(store)
    plans = st.resolve_streams(cfg, mesh, resolve_config(cfg), ds, starts=[(0, None)],
                               clock=None)
    assert set(plans) == {"ocean"}
    assert plans["ocean"].coverage.startswith("not checked")


def test_cadence_wiring_on_source_stamps(tmp_path, capsys, probe):
    """A configured run on daily records reading monthly means stamped at the window start
    (``time_stamp: start``, ``time_window: calendar_month``) with a 30-day limit: ``kelp
    info`` refuses naming the source stamps 2005-01-01T00:00:00 and 2005-02-01T00:00:00
    (31 days), exit 1; a 31-day limit passes.  Mutant: ``resolve_streams`` checking the
    placed instants -> red (it names March and April)."""
    mp, data, seeds = _primary(tmp_path, 120, step=DAY)
    f = _cf_stream(tmp_path / "chl.nc", {"PhyChl": 2}, [0, 31, 59, 90],
                   t_units="days since 2005-01-01 00:00:00")
    for limit, rc_want in ((2592000.0, 1), (2678400.0, 0)):
        cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler", "dt": DAY},
                    time={"start_time_idx": 20, "n_steps": 60},
                    streams={"ocean": _stream_yaml(f, {"chl": "PhyChl"}, time_stamp="start",
                                                   time_window="calendar_month")},
                    modules={"stream_probe": {"fields": [{"var": "chl", "max": limit}]}})
        rc, out, err = _info(cfg, capsys)
        assert rc == rc_want, (out, err)
        if rc_want:
            assert ("error: data.aux_streams.ocean: role chl: the interval between records 0 "
                    "and 1 (2005-01-01T00:00:00 .. 2005-02-01T00:00:00) is 31 days") in err


def test_run_context_carries_stream_fields(tmp_path, probe):
    """The run resolves the streams before the modules' preflight: the module's context in
    ``run_tracking`` carries the stream's roles (whatever the rest of the run does).
    Mutant: the run's context built without ``stream_fields`` -> red."""
    from kelp.api.preflight import StreamFieldInfo
    import kelp.tracking as tr
    from kelp.core.config import load_config
    mp, data, seeds = _primary(tmp_path, 12)
    f = _cf_stream(tmp_path / "s.nc", {"PhyChl": 2}, list(range(12)),
                   units={"PhyChl": "mg m-3"})
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"n_steps": 3}, streams={"ocean": _stream_yaml(f, {"chl": "PhyChl"})},
                modules={"stream_probe": {}})
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tr.run_tracking(load_config(str(cfg)))
        except Exception:                      # the stream reads come with the sampler
            pass
    assert StreamProbe.SEEN[0] == {
        ("ocean", "chl"): StreamFieldInfo("ocean", "chl", ("PhyChl",), "mg m-3", False)}


# ---------------------------------------------------------------------------
# coverage and the record rule agree to the last bit
# ---------------------------------------------------------------------------

def test_coverage_and_records_agree_at_band_edges():
    """Sample times ``T[k] ± band`` (float64, at bases 0, 1e7 and 3.1536e8 s, where
    ``T[k] ± band`` rounds away from ``T[k]``): every time ``check_coverage`` accepts
    resolves in ``stream_records`` and ``_records_of`` to the same records, every time it
    refuses ``stream_records`` refuses too; at base 0 the edge ``T[0] − band`` is exactly
    ``band`` away and is covered (the closed span).  Mutants:
    the record rule's own interval test (``T[a] + band < s < T[a+1] − band``) or
    ``check_coverage`` on ``T[0] − band <= lo`` -> red ("lies outside the stream's
    records"); ``<=`` made ``<`` in the coverage predicate -> red."""
    band = st.stream_band(H)
    rounded_away = 0
    for base in (0.0, 1e7, 3.1536e8):
        T = base + np.arange(3, dtype=np.float64) * H
        ax = _axis(T)
        for k in range(T.size):
            for s in (T[k] - band, T[k] + band):
                rounded_away += abs(s - T[k]) > band
                try:
                    st.check_coverage(ax, np.array([s]), band, where="data.aux_streams.ocean")
                except ValueError:
                    with pytest.raises(ValueError, match="lies outside the stream's records"):
                        st.stream_records(s, T, band)
                    continue
                ia, ib, w = st.stream_records(s, T, band)
                ja, jb = st._records_of(np.array([s]), T, band)
                assert (ia, ib) == (int(ja[0]), int(jb[0]))
                assert 0.0 <= w < 1.0
        if base == 0.0:       # T[0] − (T[0] − band) == band exactly: on the closed edge
            assert T[0] - (T[0] - band) == band
            st.check_coverage(ax, np.array([T[0] - band]), band, where="data.aux_streams.ocean")
            assert st.stream_records(T[0] - band, T, band) == (0, 0, 0.0)
    assert rounded_away > 0          # the case that rounds away from the record occurs


# ---------------------------------------------------------------------------
# resident records sized on the run's grid
# ---------------------------------------------------------------------------

@pytest.fixture
def plans_made(monkeypatch):
    """Every ``StreamPlan`` ``resolve_streams`` makes."""
    made = []
    real = st.StreamPlan

    def spy(*args, **kwargs):
        plan = real(*args, **kwargs)
        made.append(plan)
        return plan

    monkeypatch.setattr(st, "StreamPlan", spy)
    return made


def _quiet_run(cfg):
    import kelp.tracking as tr
    with redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tr.run_tracking(cfg)


def test_resident_bytes_fesom2_max_levels(tmp_path, probe, plans_made):
    """A 3-D FESOM2 run cut to ``mode.max_levels: 3`` reading a full-depth stream
    variable on the 4 layers of ``nz1``: one record holds 81 nodes x 2 layers in use
    (8 B each), not the store's 4 layers.  Mutant: the size taken from the store -> red
    (2592 B per record instead of 1296)."""
    from tests import test_uv_vertical_elements_run as elem_run
    env = elem_run._env(tmp_path / "env")
    mesh = elem_run._load_mesh(env[0])
    f = _fesom2_stream(tmp_path / "chl.nc", mesh.n_nodes, {"PhyChl": ("nz1", elem_run.K - 1)}, 8,
                       epoch="seconds since 1958-01-01 00:00:00",
                       times=83700.0 + 86400.0 * np.arange(8))
    cfg = _with(elem_run._cfg(env, n_steps=2, max_levels=3),
                {"ocean": _stream_yaml(f, {"chl": "PhyChl"}, reader="fesom2")},
                {"stream_probe": {}})
    _quiet_run(cfg)
    (plan,) = plans_made
    assert plan.resident_records >= 1
    assert plan.resident_bytes == plan.resident_records * 8 * mesh.n_nodes * 2


def test_resident_bytes_latlon_cyclic_column(tmp_path, probe, plans_made):
    """A global latitude-longitude stream whose file repeats its first column at 360°:
    one record holds 3 x 4 values (the repeated column dropped), not 3 x 5.  Mutant: the
    size taken from the store -> red."""
    mp, data, seeds = _primary(tmp_path, 12)
    f = tmp_path / "s.nc"
    xr.Dataset(
        {"PhyChl": (("time", "lat", "lon"), np.ones((12, 3, 5)), {"units": "mg m-3"})},
        coords={"time": ("time", np.arange(12.0), {"units": "hours since 2005-01-01 00:00:00",
                                                    "calendar": "standard"}),
                "lat": ("lat", [60.0, 70.0, 80.0], {"units": "degrees_north"}),
                "lon": ("lon", [0.0, 90.0, 180.0, 270.0, 360.0], {"units": "degrees_east"})}
    ).to_netcdf(f)
    from kelp.core.config import load_config
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"n_steps": 3}, streams={"ocean": _stream_yaml(f, {"chl": "PhyChl"})},
                modules={"stream_probe": {}})
    _quiet_run(load_config(str(cfg)))
    (plan,) = plans_made
    assert (plan.grid.nlat, plan.grid.nlon) == (3, 4)
    assert plan.resident_records >= 1
    assert plan.resident_bytes == plan.resident_records * 8 * 3 * 4


def test_resident_bytes_healpix_mesh_nodes(tmp_path, probe, plans_made):
    """A 3-D HEALPix run on a mesh of fewer nodes than the store's cells, reading a
    full-depth stream variable: one record holds the mesh's nodes times its layers, not
    the store's cells times the store's levels.  Mutant: the size taken from the store ->
    red."""
    pytest.importorskip("healpy")
    from tests import test_healpix_vertical_axes as hv
    store = hv._vstore(tmp_path / "p.nc", pad=False)
    good = hv._vstore(tmp_path / "s_good.nc", pad=True, layer_dim="level_s")
    cfg = _with(hv._cfg(tmp_path, store, "good", sample=()),
                {"ocean": _stream_yaml(good, {"chl": "avg_thetao"}, reader="healpix")},
                {"stream_probe": {}})
    _quiet_run(cfg)
    (plan,) = plans_made
    n, k = plan.grid.n_nodes, int(np.asarray(plan.grid.mesh.sigma).size)
    assert n < int(plan.ds.sizes["value"])
    assert plan.resident_records >= 1
    assert plan.resident_bytes == plan.resident_records * 8 * n * (k - 1)


# ---------------------------------------------------------------------------
# a run without streams never imports engine.streams
# ---------------------------------------------------------------------------

def test_run_without_streams_does_not_import_streams(tmp_path):
    """A 3-D run with the buoyancy module and no ``data.aux_streams``, in a fresh
    interpreter: ``kelp.engine.streams`` is never imported.  Red on the unguarded
    preflight (it imported the module for every run with modules)."""
    import os
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "probe_run.py"
    script.write_text(
        "import io, sys, warnings\n"
        "from contextlib import redirect_stdout\n"
        "from pathlib import Path\n"
        "from tests import test_uv_vertical_elements_run as elem_run\n"
        "from kelp.tracking import run_tracking\n"
        "work = Path(sys.argv[1])\n"
        "cfg = elem_run._cfg(elem_run._env(work / 'env'), n_steps=1)\n"
        "cfg.modules = {'buoyancy': {'w_sink': {'source': 'constant', 'value': 1.0e-3},\n"
        "                            'surface_outcome': 'clamp_alive',\n"
        "                            'bed_outcome': 'clamp_alive'}}\n"
        "with redirect_stdout(io.StringIO()), warnings.catch_warnings():\n"
        "    warnings.simplefilter('ignore')\n"
        "    run_tracking(cfg)\n"
        "assert Path(cfg.data.output_path).exists()\n"
        "print('streams imported:', 'kelp.engine.streams' in sys.modules)\n")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(root / "src"), str(root)])
    out = subprocess.run([sys.executable, "-B", str(script), str(tmp_path / "work")], cwd=root,
                         env=env, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "streams imported: False" in out.stdout, out.stdout


@pytest.mark.parametrize("late, clock, warns", [
    (0.5, {"time_averaging": "mean"}, True), (1.0, {"time_averaging": "mean"}, False),
    (0.5, {"time_averaging": "instant"}, False),
    (0.5, {"time_stamp": "centre", "time_window": "1 h"}, False)])
def test_a_mean_stream_stamped_at_the_centre_of_its_bounds(tmp_path, capsys, probe, late, clock,
                                                           warns):
    """The text of the run's own output with the keys of the stream, in the run and in
    ``kelp info``."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    mp, data, seeds = _primary(tmp_path, 12)
    start = np.arange(24, dtype=np.float64) - 2.0
    f = _cf_stream(tmp_path / "s.nc", {"PhyChl": 2}, list(start + late))
    with xr.open_dataset(f, decode_times=False) as ds:
        ds = ds.load()
    ds["time"].attrs["bounds"] = "time_bnds"
    ds["time_bnds"] = (("time", "bnds"), np.stack([start, start + 1.0], axis=1))
    ds.to_netcdf(f)
    cfg = _yaml(tmp_path, mp, data, seeds, numerics={"integrator": "euler"},
                time={"start_time_idx": 1, "n_steps": 3},
                streams={"ocean": _stream_yaml(f, {"chl": "PhyChl"}, **clock)},
                modules={"stream_probe": {}})
    rc, out, err = _info(cfg, capsys)
    assert rc == 0, err
    text = ("data.aux_streams.ocean.time_averaging is 'mean', which takes each stamp as the END "
            "of its averaging window, but the time bounds of the files put it at the CENTRE. The "
            "records are placed half a window early. Set data.aux_streams.ocean.time_stamp: "
            "centre and data.aux_streams.ocean.time_window (calendar_year, calendar_month, "
            "calendar_day or a length such as '5 d') in place of data.aux_streams.ocean.time_averaging")
    assert ("half a window early" in out) is warns and (text in out) is warns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_tracking(load_config(str(cfg)))
    assert [str(w.message) for w in caught if "half a window" in str(w.message)] == [text] * warns


def test_a_threshold_of_one_day_is_that_of_the_ice():
    """Without a key: records of the ice more than a day apart give a warning on the slow drift; a
    refusing limit asks for the module's cadence; one record has no interval to warn about."""
    labels = ("a", "b", "c")
    kw = dict(name="ice", role="conc", n_records=3)
    text = st.check_cadence(np.arange(3) * 5 * DAY, labels, np.arange(3), max_interval_s=None,
                            warn_interval_s=DAY, **kw)
    assert text.endswith("is 5 days (432000 s), longer than a day; means over longer periods give "
                         "too slow a drift of the ice, and interpolation in time does not bring it "
                         "back")
    assert st.check_cadence(np.zeros(1), ("a",), np.zeros(1, int), max_interval_s=None,
                            warn_interval_s=DAY, name="ice", role="conc", n_records=1) is None
    kw["warn_interval_s"] = None
    with pytest.raises(ValueError, match="give the stream records at the module's cadence$"):
        st.check_cadence(np.arange(3) * DAY, labels, np.arange(3), max_interval_s=3 * H, **kw)
