"""Compatibility record and JOB_TIME_KEYS tests for the new TimeConfig keys."""
from __future__ import annotations

import json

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
