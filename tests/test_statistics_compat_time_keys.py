"""Compatibility record and JOB_TIME_KEYS tests for the new TimeConfig keys."""
from __future__ import annotations

import json

import pytest

from kelp.core.config import NumericsConfig, TimeConfig
from kelp.statistics.merge import JOB_TIME_KEYS
from tests import _stats_synth as synth


_SECTION = {
    "grids": {"g": {"lonlat": {"lon": [3, 7, 1.0], "lat": [3, 7, 1.0]}}},
    "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}],
}

_BASE_TIME_KEYS = {
    "start_time_idx",
    "end_time_idx",
    "n_steps",
    "on_exhausted",
    "num_runs",
    "run_interval",
    "n_pulses",
    "pulse_interval",
    "start_date",
    "duration_days",
}


def test_compat_time_without_new_keys(tmp_path):
    """When max_age_days and release_dates are at their None defaults, compat_record
    drops them so existing stores keep identical run.text and SHA-256."""
    case = synth.case_2d(n_time=4)
    stats = synth.stats_for(
        _SECTION, case, tmp_path, n_particles=2, planned_steps=4,
        numerics=NumericsConfig(dt=3600.0),
    )
    run_doc = json.loads(stats.compat["run"]["text"])
    assert set(run_doc["time"].keys()) == _BASE_TIME_KEYS


def test_compat_time_with_keys(tmp_path):
    """A set max_age_days appears in compat['run']['text'] while an unset
    release_dates stays omitted."""
    case = synth.case_2d(n_time=4)
    stats = synth.stats_for(
        _SECTION, case, tmp_path, n_particles=2, planned_steps=4,
        numerics=NumericsConfig(dt=3600.0),
        time=TimeConfig(max_age_days=2.0),
    )
    run_doc = json.loads(stats.compat["run"]["text"])
    assert run_doc["time"]["max_age_days"] == 2.0
    assert "release_dates" not in run_doc["time"]


def test_job_time_keys():
    """JOB_TIME_KEYS includes release_dates so jobs with different release_dates
    can merge while max_age_days remains compared across jobs."""
    assert "release_dates" in JOB_TIME_KEYS
    assert "max_age_days" not in JOB_TIME_KEYS


# ---------------------------------------------------------------------------
# Merges of stores that differ in the new keys
# ---------------------------------------------------------------------------

#: The calendar of the stores written by hand.
_EPOCH = ("seconds since 2001-01-01 00:00:00", "proleptic_gregorian")
#: Counts by cell, with a merged scope large enough for two jobs.
_HAND = {"grids": _SECTION["grids"], "headroom": {"particles": 100, "steps": 100},
         "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}


_DATES_A = ["2001-01-01T00:00", "2001-01-01T01:00"]
_DATES_B = ["2001-01-01T00:00", "2001-01-01T02:00"]


def _store(tmp_path, name, *, time=None, job=None, particle_offset=0, t_g0=0.0,
           n_steps=4, n_particles=3):
    """A store written by a statistics set driven by hand (as the hand-made
    stores of ``tests/test_statistics_merge.py``), with the given ``time``
    section in its compatibility record."""
    import dataclasses

    import numpy as np
    import xarray as xr

    from kelp.core.particles import make_state

    ds = xr.Dataset(coords={"time": ("time", np.arange(2, dtype=np.float64),
                                     {"units": _EPOCH[0], "calendar": _EPOCH[1]})})
    case = dataclasses.replace(synth.case_2d(n_time=2), ds=ds)
    num = NumericsConfig(dt=3600.0, integrator="euler")
    section = _HAND if job is None else dict(_HAND, job=job)
    path = tmp_path / name
    stats = synth.stats_for(section, case, tmp_path, n_particles=n_particles,
                            planned_steps=n_steps, numerics=num, output_path=str(path),
                            particle_offset=particle_offset, time=time)
    lon, lat = np.full(n_particles, 5.0), np.full(n_particles, 5.0)
    from kelp.core.release import resolve_max_age_steps
    max_age = getattr(time, "max_age_days", None)
    extra = {} if max_age is None else {"max_age_steps": resolve_max_age_steps(max_age, 3600.0)}
    stats.begin(mesh=case.mesh, state=make_state(lon, lat), mode=case.mode, numerics=num,
                t_g0=float(t_g0), on_axis=True, epoch=_EPOCH, dt=3600.0, direction=1,
                start_step_i=0, n_steps=n_steps, particle_offset=particle_offset,
                realization_id=0, **extra)
    for g in range(n_steps):
        stats.update(make_state(lon, lat), make_state(lon, lat), g)
    stats.commit(n_steps - 1)
    return path


def _merge(inputs, out, kind, **kw):
    from kelp.statistics.merge import concat_statistics
    return concat_statistics([str(p) for p in inputs], str(out), kind=kind, **kw)


def _pair(tmp_path, kind, time_a, time_b):
    """Two stores that differ only in their ``time`` section, laid out as two
    shards, two copies of one leg (refused by the compatibility record before
    any step check) or two jobs."""
    if kind == "shards":
        a = _store(tmp_path, "a.zarr", time=time_a, particle_offset=10)
        b = _store(tmp_path, "b.zarr", time=time_b, particle_offset=13)
        return [a, b], {"expected_particles": 6}
    if kind == "legs":
        return [_store(tmp_path, "a.zarr", time=time_a),
                _store(tmp_path, "b.zarr", time=time_b)], {}
    a = _store(tmp_path, "a.zarr", time=time_a, job=0)
    b = _store(tmp_path, "b.zarr", time=time_b, job=1, t_g0=4 * 3600.0)
    return [a, b], {}


@pytest.mark.parametrize("kind", ["shards", "jobs"])
def test_merge_pairs_agreeing_on_the_keys_merge(tmp_path, kind):
    """The control of the refusals below: the same shards or jobs with an
    equal time section merge (two copies of one leg are refused for another
    reason, so the legs case has no control)."""
    same = TimeConfig(max_age_days=2.0, release_dates=_DATES_A)
    ins, kw = _pair(tmp_path, kind, same, same)
    out = tmp_path / "m.zarr"
    _merge(ins, out, kind, **kw)
    assert out.exists()


@pytest.mark.parametrize("kind,other", [
    ("shards", 3.0), ("legs", 3.0),
    ("shards", None), ("legs", None), ("jobs", None),
], ids=["differing-shards", "differing-legs", "unset-shards", "unset-legs", "unset-jobs"])
def test_merge_refuses_differing_max_age(tmp_path, kind, other):
    """Shards and legs with different time.max_age_days, and stores with it
    set in one and unset in the other, are refused, naming the key (jobs
    that all set it may differ in its value).  Killed by adding max_age_days
    to JOB_TIME_KEYS (the jobs case) and by always dropping it from the
    compatibility record (every case)."""
    time_b = TimeConfig(max_age_days=other) if other is not None else None
    ins, kw = _pair(tmp_path, kind, TimeConfig(max_age_days=2.0), time_b)
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"run\.time\.max_age_days"):
        _merge(ins, out, kind, **kw)
    assert not out.exists()


@pytest.mark.parametrize("kind", ["shards", "legs"])
def test_merge_refuses_differing_release_dates_on_shards_and_legs(tmp_path, kind):
    """Shards and legs of one run must agree on time.release_dates.  Killed by
    always dropping release_dates from the compatibility record."""
    ins, kw = _pair(tmp_path, kind, TimeConfig(release_dates=_DATES_A),
                    TimeConfig(release_dates=_DATES_B))
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"run\.time\.release_dates"):
        _merge(ins, out, kind, **kw)
    assert not out.exists()


def test_merge_allows_differing_release_dates_on_jobs(tmp_path):
    """Jobs of one experiment may differ in time.release_dates (and in the
    n_pulses they set).  Killed by removing release_dates from JOB_TIME_KEYS."""
    ins, kw = _pair(tmp_path, "jobs", TimeConfig(release_dates=_DATES_A),
                    TimeConfig(release_dates=_DATES_B[:1]))
    out = tmp_path / "m.zarr"
    _merge(ins, out, "jobs", **kw)
    assert out.exists()
