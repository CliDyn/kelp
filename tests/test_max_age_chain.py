"""``time.max_age_days`` and ``time.release_dates`` through the leg driver.

The fenced ``leg_driver.py`` block of
``.claude/skills/kelp-experiment/references/campaign-templates.md`` is run as
it is (``tests/_stats_chain.exec_driver``), one chunk per job, so every chunk
after the first resumes from a numbered restart.  A particle released at
global step ``r`` with a maximum age of ``N`` steps moves in the steps
``r .. r+N-1`` and is EXPIRED from the start of step ``e = r + N`` (its
retirement step).  With three pulses two steps apart (``r = 0, 2, 4``) and
``N = 3`` the retirement steps are 3, 5 and 7; the chunks of 3, 5 and 7
steps start a resumed job on each of them, and the cuts at 6 and 9 fall
inside the life of the last pulse and after every expiry.  The concatenated
segments equal the uncut ``run_tracking`` output and the legs-merged
statistics stores equal its store.  ``run_legs`` (the driver's loop
re-written with the same calls) adds cuts on every retirement step with
checkpoints inside the chunks.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests import _stats_chain as chain
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

#: Three steps of one hour.
MAX_AGE_DAYS = 3.0 / 24.0
N_STEPS = 10
SECTION = {
    "grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
    "cohorts": {"by": ["release_time"]},
    "end_record": True,
    "items": [
        # ages 1, 3 (= the maximum age: counted at the position) and 4 steps (ended, expired)
        {"name": "s", "type": "snapshots", "grid": "g", "by": ["cell", "cohort"],
         "ages_days": [1.0 / 24.0, 3.0 / 24.0, 4.0 / 24.0], "per_particle": True},
        {"name": "f", "type": "failures", "by": ["cohort"]},
    ],
}
VARS = ("time", "lon", "lat", "z", "status")


def _open(path):
    import xarray as xr
    path = str(path)
    if path.endswith(".zarr"):
        return xr.open_zarr(path, consolidated=False, decode_times=False)
    return xr.open_dataset(path, decode_times=False)


def _records(paths, names=VARS):
    """``{var: array}`` of the trajectory files, concatenated along the record dim."""
    parts = {v: [] for v in names}
    for p in paths:
        with _open(p) as ds:
            for v in names:
                parts[v].append(np.asarray(ds[v].values))
    return {v: np.concatenate(parts[v], axis=parts[v][0].ndim - 1) for v in names}


def _attrs(path):
    with _open(path) as ds:
        return dict(ds.attrs)


def _reference(config_yaml):
    """``(config, records)`` of ``run_tracking`` on the same configuration."""
    import warnings

    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    cfg = load_config(str(config_yaml))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
    return cfg, _records([cfg.data.output_path], VARS + ("release_time",))


def _jobs(monkeypatch, cfg_yaml, seg, rdir, every):
    """Run the driver block one chunk per job until the chain is complete;
    the segments in step order."""
    n_chunks = -(-N_STEPS // every)
    for _ in range(n_chunks):
        with monkeypatch.context() as m:
            chain.exec_driver(cfg_yaml, seg, rdir, every=every,
                              budget_s=chain.budget_stop(m, 1))
    segs = sorted(p for p in os.listdir(seg) if p.startswith("part_") and p.endswith(".zarr"))
    assert segs == [f"part_{g:08d}.zarr" for g in range(0, N_STEPS, every)]
    return [seg / s for s in segs]


def _pulsed_yaml(tmp_path, *, statistics=SECTION, max_age_days=MAX_AGE_DAYS, **kw):
    return synth.case_2d_yaml(tmp_path, n_steps=N_STEPS, statistics=statistics, n_pulses=3,
                              pulse_interval=7200.0, max_age_days=max_age_days, **kw)


def _stats_store(cfg):
    out = Path(cfg.data.output_path)
    return out.with_name(f"{out.stem}_stats.zarr")


# ---------------------------------------------------------------------------
# The template
# ---------------------------------------------------------------------------

def test_template_names_the_expiry_calls():
    """The driver block resolves the maximum age once, checks it on a resume,
    passes it to the run and to the numbered restart, and releases at the
    dates.  Red on the block without the calls."""
    code = chain.driver_code()
    compile(code, chain.DRIVER_FILE, "exec")
    assert "_validate_restart_max_age(" in code
    assert code.count("max_age_steps=NMAX") >= 2
    assert "release_offsets=" in code
    assert "resolve_max_age_steps(" in code
    assert "release_clock_origin(" in code and "release_date_offsets(" in code


# ---------------------------------------------------------------------------
# Pulses in flight across restarts
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("every", [3, 5, 7])
def test_pulses_in_flight_survive_restarts_with_expiry(every, tmp_path, monkeypatch):
    """Three pulses (release steps 0, 2, 4), a maximum age of 3 steps
    (retirement steps 3, 5, 7), one chunk of ``every`` steps per job: the
    resumed jobs start on a retirement step (3, 5 or 7), inside the life of
    the last pulse (6) or after every expiry (9).  The segments equal the
    uncut run (status exactly, positions bit for bit), every numbered
    restart stores ``restart_max_age_steps = 3``, and the legs-merged
    statistics equal the uncut store.

    Red on the block without the maximum age: the statistics set, built for
    ``time.max_age_days``, refuses the run call without ``max_age_steps``;
    the mutant that drops ``max_age_steps=NMAX`` from ``write_restart_file``
    alone leaves the numbered restarts without ``restart_max_age_steps``, and
    the next job's restart check refuses them ("written with
    time.max_age_days off")."""
    import netCDF4

    from kelp.statistics.merge import concat_statistics
    from kelp.statistics.store import read_generation
    from tests.test_statistics_merge import assert_stores_equal

    y = _pulsed_yaml(tmp_path)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    segs = _jobs(monkeypatch, y, seg, rdir, every)
    cfg, ref = _reference(y)
    got = _records(segs)
    for v in VARS:
        assert_bitwise(got[v], ref[v], v)
    # the uncut run expires every particle once, at its retirement step
    st = ref["status"]
    assert st.shape == (18, N_STEPS)
    rel = np.repeat([0, 2, 4], 6)
    for p in range(18):
        e = rel[p] + 3
        assert np.all(st[p, rel[p]:e] == 1), p                 # records after steps r .. e-1
        assert np.all(st[p, e:] == 5), p                       # records after steps e ...
        assert np.all(np.isfinite(ref["lon"][p, rel[p]:e + 1])), p   # the record after step e holds the position
        assert np.all(np.isnan(ref["lon"][p, :rel[p]])), p      # dormant before the release
        assert np.all(np.isnan(ref["lon"][p, e + 1:])), p
    restarts = sorted(rdir.iterdir())
    assert [r.name for r in restarts] == [f"restart_step{min(g + every, N_STEPS) - 1:08d}.nc"
                                         for g in range(0, N_STEPS, every)]
    for r in restarts:
        with netCDF4.Dataset(str(r)) as ds:
            assert int(ds.getncattr("restart_max_age_steps")) == 3, r.name
    for s in segs:
        a = _attrs(s)
        assert float(a["max_age_days"]) == MAX_AGE_DAYS and int(a["max_age_steps"]) == 3, s
    stores = [seg / f"stats_{g:08d}.zarr" for g in range(0, N_STEPS, every)]
    merged = concat_statistics([str(p) for p in stores], str(tmp_path / "m.zarr"), kind="legs")
    assert_stores_equal(merged, _stats_store(cfg))
    gen = read_generation(str(merged))
    trans = list(gen["coords"]["f"]["transition"][0])
    f = gen["dense"]["f"]["count"][0]
    assert int(f[..., trans.index("alive_to_expired")].sum()) == 18
    ended = gen["dense"]["s"]["ended"][0]                    # (snapshot_age, cohort, end_state)
    assert list(gen["coords"]["s"]["end_state"][0]) == ["beached", "outside", "expired"]
    assert int(ended[2, :, 2].sum()) == 18 and int(ended[:2].sum()) == 0
    assert int(gen["dense"]["s"]["count"][0][..., 1].sum()) == 18   # age 3 = the maximum age
    tab = gen["tables"]["_set"]
    assert tab["end_status"][0].tolist() == [3] * 18
    assert tab["end_n"][0].tolist() == (rel + 3 + 1).tolist()


def test_run_legs_cuts_on_every_retirement_step(tmp_path):
    """The driver's loop in process (``run_legs``) with jobs ending on the
    retirement steps 3, 5 and 7 and checkpoints every two steps inside the
    chunks: the segments and the legs-merged stores equal the uncut run.

    Red on a ``_job`` without the maximum age (the statistics set refuses
    the run call without ``max_age_steps``)."""
    from kelp.core.config import load_config
    from kelp.statistics.merge import concat_statistics
    from tests.test_statistics_merge import assert_stores_equal

    y = _pulsed_yaml(tmp_path)
    cfg = load_config(str(y))
    out = chain.run_legs(cfg, tmp_path / "w", every=4, cuts=(3, 5, 7), checkpoint_freq=2)
    assert [j["first_step"] for j in out["jobs"]] == [0, 3, 5, 7]
    cfg_ref, ref = _reference(y)
    got = _records(out["segments"])
    for v in VARS:
        assert_bitwise(got[v], ref[v], v)
    merged = concat_statistics(out["stores"], str(tmp_path / "m.zarr"), kind="legs")
    assert_stores_equal(merged, _stats_store(cfg_ref))
    for r in out["restarts"]:
        from kelp.writers import load_restart
        assert load_restart(r)["max_age_steps"] == 3, r


# ---------------------------------------------------------------------------
# A resume under another maximum age
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "leg1_days,leg2_days,leg2_dt",
    [
        (MAX_AGE_DAYS, 4.0 / 24.0, 3600.0),
        (MAX_AGE_DAYS, None, 3600.0),
        (None, MAX_AGE_DAYS, 3600.0),
        (MAX_AGE_DAYS, MAX_AGE_DAYS, 1800.0),
    ],
    ids=["changed", "removed", "added", "dt_changed"],
)
def test_resume_with_changed_max_age_refused(leg1_days, leg2_days, leg2_dt, tmp_path, monkeypatch):
    """Leg 1 writes a numbered restart, then leg 2 edits ``time.max_age_days``
    (changed, removed, or added) or ``numerics.dt`` (changing the step count):
    leg 2 is refused before its segment exists, the message names
    ``time.max_age_days``.

    Red on the block without ``_validate_restart_max_age`` (leg 2 runs)."""
    y = _pulsed_yaml(tmp_path, statistics=None, max_age_days=leg1_days)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    with monkeypatch.context() as m:
        chain.exec_driver(y, seg, rdir, every=3, budget_s=chain.budget_stop(m, 1))
    assert sorted(p.name for p in rdir.iterdir()) == ["restart_step00000002.nc"]
    doc = yaml.safe_load(y.read_text())
    if leg2_days is None:
        doc["time"].pop("max_age_days", None)
    else:
        doc["time"]["max_age_days"] = leg2_days
    doc["numerics"]["dt"] = leg2_dt
    y.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ValueError, match=r"time\.max_age_days"):
        chain.exec_driver(y, seg, rdir, every=3)
    assert not (seg / "part_00000003.zarr").exists()


# ---------------------------------------------------------------------------
# Release dates
# ---------------------------------------------------------------------------

def test_release_dates_through_the_driver(tmp_path, monkeypatch):
    """Two release dates (steps 1 and 4 from the first record) with a
    maximum age of 3 steps, one chunk of 3 steps per job: the segments equal
    ``run_tracking`` (status, positions, ``release_time``) and carry its
    ``release_dates`` attribute.

    Red on the block without the dates: ``build_release_state`` refuses two
    pulses without an interval."""
    dates = ["2001-01-31T01:00:00", "2001-01-31T04:00:00"]
    y = synth.case_2d_yaml(tmp_path, n_steps=N_STEPS, release_dates=dates,
                           max_age_days=MAX_AGE_DAYS)
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    segs = _jobs(monkeypatch, y, seg, rdir, 3)
    _cfg, ref = _reference(y)
    got = _records(segs, VARS + ("release_time",))
    for v in VARS:
        assert_bitwise(got[v], ref[v], v)
    t0 = float(ref["time"][0]) - 3600.0                      # the record after step 0
    assert (ref["release_time"] - t0).tolist() == [3600.0] * 6 + [4 * 3600.0] * 6
    for s in segs:
        assert_bitwise(np.asarray(_records([s], ("release_time",))["release_time"]),
                       ref["release_time"], f"{s.name} release_time")
        assert _attrs(s)["release_dates"] == ",".join(dates)


def test_release_dates_with_default_time_averaging(tmp_path, monkeypatch):
    """FESOM2 with ``data.time_averaging`` omitted, discrete mode, and two
    release dates on the mean window midpoints: the driver resolves the
    mesh's default averaging (``mean``) before shifting record times, so its
    segments equal ``run_tracking`` (status, positions, ``release_time``)
    and stamp ``time_averaging = 'mean'``.

    Red on a driver that checks ``cfg.data.time_averaging == 'mean'``
    directly without ``default_time_averaging``: ``ft`` stays unshifted and
    ``release_date_offsets`` refuses the midpoint dates as off the step
    grid."""
    dates = ["2001-01-31T00:30:00", "2001-01-31T02:30:00"]
    y = synth.case_2d_yaml(tmp_path, n_steps=N_STEPS, release_dates=dates,
                           max_age_days=MAX_AGE_DAYS)
    doc = yaml.safe_load(y.read_text())
    doc["data"].pop("time_averaging", None)
    doc["numerics"]["temporal_interp"] = False
    y.write_text(yaml.safe_dump(doc, sort_keys=False))
    seg, rdir = tmp_path / "seg", tmp_path / "rst"
    segs = _jobs(monkeypatch, y, seg, rdir, 3)
    _cfg, ref = _reference(y)
    got = _records(segs, VARS + ("release_time",))
    for v in VARS:
        assert_bitwise(got[v], ref[v], v)
    for s in segs:
        assert_bitwise(np.asarray(_records([s], ("release_time",))["release_time"]),
                       ref["release_time"], f"{s.name} release_time")
        assert _attrs(s)["time_averaging"] == "mean"
        assert _attrs(s)["release_dates"] == ",".join(dates)
