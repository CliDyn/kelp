"""Reading statistics stores: ``kelp.statistics.open_statistics``.

The stores come from the real tracker on the 2-D case of
``tests/_stats_synth.py`` (hourly records from 2001-01-31T00:00 on the
proleptic Gregorian calendar, ``u = 0.3`` m/s east, ``dt = 3600`` s, so the
end of global step ``g`` is hour ``g + 1``) and from merges with
``concat_statistics``.  Each item is an ``xarray.Dataset`` with the derived
denominators (``steps_in_window``, ``steps_in_window_cohort``) and the age
intervals; rows gain a ``time`` column, tables the last covered step of
every row; ``calendar_day`` is defined only where the day of an age bin is
exact.
"""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

import kelp
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
#: A cap crossed twice by the particle released at (3.5 E, 5 N), which moves
#: east at about 0.0097 degrees per hour: in its steps 3 and 6 after release.
CAP = [[3.53, 4.9], [3.53, 5.1], [3.56, 5.1], [3.56, 4.9]]
#: Crossings of :data:`CAP` by calendar day, with the summary and the log.
CROSSINGS = {"name": "x", "type": "crossings", "by": ["line", "window"], "window": "d",
             "per_particle": True, "log": True,
             "lines": {"inline": [{"name": "cap", "coords": CAP}]}}
#: Counts by cell, calendar day and release cohort; counts by day sampled every
#: second step; the crossings.  The merged scope holds every merge below.
DAILY = {
    "grids": GRID,
    "windows": {"d": {"every": "1D"}},
    "cohorts": {"by": ["release_time"]},
    "headroom": {"particles": 100, "steps": 100},
    "items": [
        {"name": "presence", "type": "counts", "by": ["cell", "window", "cohort"], "grid": "g",
         "window": "d"},
        {"name": "sampled", "type": "counts", "by": ["window"], "window": "d", "every_steps": 2},
        CROSSINGS,
    ],
}
#: Counts by release cohort and daily age bin, their twin by calendar day, and
#: counts by cohort and ten-day age bin.
AGES = {
    "windows": {"d": {"every": "1D"}},
    "cohorts": {"by": ["release_time"]},
    "age_bins": {"a1": {"every_days": 1, "max_days": 3},
                 "a10": {"every_days": 10, "max_days": 20}},
    "items": [
        {"name": "ca", "type": "counts", "by": ["cohort", "age"], "age_bins": "a1"},
        {"name": "tw", "type": "counts", "by": ["window"], "window": "d"},
        {"name": "ca10", "type": "counts", "by": ["cohort", "age"], "age_bins": "a10"},
    ],
}


class _Kill(Exception):
    """A simulated kill of the process."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run(cfg):
    """``run_tracking(cfg)``; the path of its statistics store."""
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
    p = Path(cfg.data.output_path)
    return p.with_name(f"{p.stem}_stats.zarr")


def _variant(cfg, out, *, job=None, inicloud=None, **time):
    """``cfg`` with another trajectory path (and so another store), seed file,
    job key or time fields."""
    data = dataclasses.replace(cfg.data, output_path=str(out),
                               **({} if inicloud is None else {"inicloud": str(inicloud)}))
    kw = {"data": data}
    if time:
        kw["time"] = dataclasses.replace(cfg.time, **time)
    if job is not None:
        kw["statistics"] = dataclasses.replace(cfg.statistics, job=int(job))
    return dataclasses.replace(cfg, **kw)


def _merge(inputs, out, kind, **kw):
    from kelp.statistics.merge import concat_statistics
    return concat_statistics([str(p) for p in inputs], str(out), kind=kind, **kw)


def _split(seeds, k, outdir):
    from split_seeds import split_seeds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return split_seeds(seeds, k, outdir=outdir)


def _open(path, **kw):
    from kelp.statistics import open_statistics
    return open_statistics(str(path), **kw)


def _cat(blocks):
    """Row blocks concatenated column by column (``{}`` without blocks)."""
    blocks = list(blocks)
    if not blocks:
        return {}
    return {c: np.concatenate([b[c] for b in blocks]) for c in blocks[0]}


def _kill_at(monkeypatch, point, nth):
    """Make the store's ``nth`` kill point ``point`` raise :class:`_Kill`."""
    from kelp.statistics import store as sstore
    seen = defaultdict(int)

    def fault(p):
        seen[p] += 1
        if p == point and seen[p] == nth:
            raise _Kill(p)
    monkeypatch.setattr(sstore, "_fault", fault)


# ---------------------------------------------------------------------------
# Shared runs
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def daily(tmp_path_factory):
    """30 hourly steps of :data:`DAILY` from 2001-01-31T00:00 (four seeds).

    ``pulsed``: two pulses, released at steps 0 and 24 (job 0); ``later``:
    one pulse from record 24 (job 1); ``whole``: one pulse from record 0 and
    ``shards`` the merge of its two particle shards; ``jobs``: the jobs merge
    of ``pulsed`` and ``later`` (rebases 0 and 24).
    """
    tmp = tmp_path_factory.mktemp("daily")
    base = synth.case_2d_config(tmp, n_particles=4, n_steps=30, n_time=56, statistics=DAILY)
    pulsed = _run(_variant(base, tmp / "a.nc", job=0, n_pulses=2, pulse_interval=86400.0))
    later = _run(_variant(base, tmp / "b.nc", job=1, start_time_idx=24))
    whole = _run(_variant(base, tmp / "c.nc"))
    files = _split(Path(base.data.inicloud), 2, tmp / "sh")
    shards = [_run(_variant(base, tmp / f"s{i}.nc", inicloud=f)) for i, f in enumerate(files)]
    return {"pulsed": pulsed, "later": later, "whole": whole,
            "shards": _merge(shards, tmp / "shards.zarr", "shards"),
            "jobs": _merge([later, pulsed], tmp / "jobs.zarr", "jobs")}


# ---------------------------------------------------------------------------
# Items
# ---------------------------------------------------------------------------

def test_items_are_datasets(daily):
    import xarray as xr
    from kelp.statistics.clock import StatsClock
    from kelp.statistics.store import read_generation
    res = _open(daily["pulsed"])
    gen = read_generation(str(daily["pulsed"]))
    assert sorted(res.items) == sorted(gen["dense"]) == ["presence", "sampled", "x"]
    ds = res.items["presence"]
    assert isinstance(ds, xr.Dataset)
    assert ds["count"].dims == ("cell", "window", "cohort")
    for item, arrays in gen["dense"].items():
        for name, (a, dims) in arrays.items():
            assert res.items[item][name].dims == tuple(dims), (item, name)
            assert_bitwise(res.items[item][name].values, a, f"{item}.{name}")
        for name, (a, dims) in gen["coords"][item].items():
            assert res.items[item][name].dims == tuple(dims), (item, name)
            np.testing.assert_array_equal(res.items[item][name].values, a, err_msg=name)
            assert res.items[item][name].dtype == a.dtype, (item, name)
        for key, value in gen["item_attrs"][item].items():
            assert res.items[item].attrs[key] == value, (item, key)
    assert ds["count"].values.sum() > 0
    assert ds["window"].values.tolist() == [20010131, 20010201]
    assert res.clock == StatsClock.from_attrs(gen["root_attrs"]) and res.clock.has_calendar
    for name in ("window_start", "window_end", "release_time"):
        assert ds[name].attrs["units"] == res.clock.units, name
        assert ds[name].attrs["calendar"] == res.clock.calendar == "proleptic_gregorian", name
    assert res.generation == gen["record"]["kelp_statistics_generation"]
    assert res.attrs["covered_steps"] == [0, 29]
    assert res.attrs["coverage"] == gen["record"]["coverage"]
    for key, value in gen["root_attrs"].items():
        assert res.attrs[key] == value, key


def test_steps_in_window(daily):
    res = _open(daily["pulsed"])
    # step ends at hours 1 ... 23 of 2001-01-31 and 24 ... 30 (midnight is the new day)
    assert res.items["presence"]["steps_in_window"].dims == ("window",)
    assert res.items["presence"]["steps_in_window"].values.tolist() == [23, 7]
    assert res.items["x"]["steps_in_window"].values.tolist() == [23, 7]
    # every second step: the step ends at the even hours 2 ... 22 and 24 ... 30
    assert res.items["sampled"]["steps_in_window"].values.tolist() == [11, 4]
    whole, shards = _open(daily["whole"]), _open(daily["shards"])
    for item in ("presence", "sampled", "x"):
        assert_bitwise(shards.items[item]["steps_in_window"].values,
                       whole.items[item]["steps_in_window"].values, item)
    assert whole.items["presence"]["steps_in_window"].values.tolist() == [23, 7]
    jobs = _open(daily["jobs"])
    ds = jobs.items["presence"]
    assert ds["window"].values.tolist() == [20010131, 20010201, 20010202]
    # the union of the steps 0 ... 29 and 24 ... 53; the sum of the jobs' own
    # counts would be [23, 30, 7] and [11, 15, 4]
    assert ds["steps_in_window"].values.tolist() == [23, 24, 7]
    assert jobs.items["sampled"]["steps_in_window"].values.tolist() == [11, 12, 4]


def test_steps_in_window_cohort(daily, tmp_path):
    res = _open(daily["pulsed"])
    ds = res.items["presence"]
    assert ds["release_step"].values.tolist() == [0, 24]
    siwc = ds["steps_in_window_cohort"]
    assert siwc.dims == ("window", "cohort") and siwc.dtype == np.int64
    # the cohort released at step 24 is first counted at the end of step 24 (hour 25)
    assert siwc.values.tolist() == [[23, 0], [7, 6]]
    assert "steps_in_window_cohort" not in res.items["sampled"]       # no cohort dim
    jobs = _open(daily["jobs"])
    dj = jobs.items["presence"]
    assert dj["release_step"].values.tolist() == [0, 24]
    # cohort 0 is held by job 0 alone (steps 0 ... 29); cohort 24 by both jobs
    # (job 0 from its second pulse, job 1 from its start: steps 24 ... 53)
    assert dj["steps_in_window_cohort"].values.tolist() == [[23, 0], [7, 23], [0, 7]]
    # cohorts without release_step (release labels; a 2-D run has no release depth)
    section = {"windows": {"d": {"every": "1D"}}, "grids": GRID,
               "labels": {"lab": {"grid": "g", "boxes": {"all": [3.0, 7.0, 3.0, 7.0]}}},
               "cohorts": {"by": ["release_label"], "release_label": {"labels": "lab"}},
               "items": [{"name": "n", "type": "counts", "by": ["window", "cohort"],
                          "window": "d"}]}
    cfg = synth.case_2d_config(tmp_path, n_particles=2, n_steps=4, statistics=section)
    by_label = _open(_run(cfg)).items["n"]
    assert "cohort" in by_label.dims and "release_label" in by_label.coords
    assert "release_step" not in by_label.coords
    assert by_label["steps_in_window"].values.tolist() == [4]
    assert "steps_in_window_cohort" not in by_label


def test_snapshots_carry_no_step_denominators(tmp_path):
    """A snapshots item counts particles at an age, not particle-steps: the
    reader attaches no steps_in_window."""
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import make_state
    case = synth.case_2d(n_time=10)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    section = {"grids": GRID, "windows": {"w": {"every_days": 0.25}},
               "cohorts": {"by": ["release_time"]},
               "items": [{"name": "s", "type": "snapshots", "by": ["cell", "window", "cohort"],
                          "grid": "g", "window": "w", "ages_days": [0.125, 0.25]}]}
    init = make_state(np.array([4.1, 5.2]), np.array([4.1, 5.6]))
    store = tmp_path / "s.zarr"
    stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=8,
                            numerics=numerics, output_path=str(store))
    synth.run(case, init, numerics, n_steps=8, stats=stats)
    res = _open(store)
    ds = res.items["s"]
    assert sorted(ds.data_vars) == ["count", "ended", "no_cohort", "outside"]
    assert ds.attrs["measure"] == "particles at age"
    assert ds["ages_days"].dims == ("snapshot_age",)
    assert ds["count"].dims == ("cell", "window", "cohort", "snapshot_age")
    assert "release_step" in ds.coords and "window_start" in ds.coords
    assert int(ds["count"].values.sum()) == 4                 # two particles at two ages


# ---------------------------------------------------------------------------
# Rows and tables
# ---------------------------------------------------------------------------

def test_rows_and_tables(daily):
    from kelp.statistics.store import iter_canonical_rows
    res = _open(daily["pulsed"])
    blocks = list(res.rows("x", chunk_rows=1))
    assert len(blocks) > 1
    got = _cat(blocks)
    ref = _cat(iter_canonical_rows(str(daily["pulsed"]), "x"))
    assert ref["g"].size >= 2
    assert list(got) == list(ref) + ["time"]
    for c in ref:
        assert_bitwise(got[c], ref[c], c)
    assert_bitwise(got["time"], res.clock.time(ref["g"], ref["frac"]), "time")
    t = res.table("x")
    assert t["last_covered_step"].dims == ("particle",)
    assert t["last_covered_step"].values.tolist() == [29] * 8
    assert t["valid"].dims == ("particle", "line") and t["valid"].dtype == bool
    np.testing.assert_array_equal(t["valid"].values, t["count"].values > 0)
    assert t["valid"].values.any() and not t["valid"].values.all()
    s = res.table("_set")
    assert s["particle"].values.tolist() == list(range(8))
    assert s["cohort"].values.tolist() == [0] * 4 + [1] * 4
    assert s["release_step"].values.tolist() == [0, 24]
    assert s["last_covered_step"].values.tolist() == [29] * 8
    assert "valid" not in s
    with pytest.raises(KeyError, match="nope"):
        res.table("nope")


def test_jobs_tables_expose_their_jobs_last_step(tmp_path):
    section = {"headroom": {"particles": 12, "steps": 72},
               "items": [{"name": "x", "type": "crossings", "by": ["line"],
                          "per_particle": True,
                          "lines": {"inline": [{"name": "cap", "coords": CAP}]}}]}
    base = synth.case_2d_config(tmp_path, n_particles=6, n_steps=48, n_time=74,
                                statistics=section)
    a = _run(_variant(base, tmp_path / "a.nc", job=0))
    b = _run(_variant(base, tmp_path / "b.nc", job=1, start_time_idx=24))
    res = _open(_merge([a, b], tmp_path / "m.zarr", "jobs"))
    for item in ("x", "_set"):
        t = res.table(item)
        assert t["job"].values.tolist() == [0] * 6 + [1] * 6, item
        assert t["last_covered_step"].values.tolist() == [47] * 6 + [71] * 6, item
    x = res.table("x")
    np.testing.assert_array_equal(x["valid"].values, x["count"].values > 0)
    assert x["valid"].values[:, 0].tolist() == ([True] + [False] * 5) * 2
    assert x["first_g"].values[[0, 6], 0].tolist() == [3, 27]


def test_row_times_in_a_jobs_store(tmp_path):
    from kelp.statistics.clock import StatsClock
    section = {"headroom": {"particles": 8, "steps": 64},
               "items": [{"name": "x", "type": "crossings", "by": ["line"], "log": True,
                          "lines": {"inline": [{"name": "cap", "coords": CAP}]}}]}
    base = synth.case_2d_config(tmp_path, n_particles=4, n_steps=8, n_time=58,
                                statistics=section)
    j0 = _run(_variant(base, tmp_path / "j0.nc", job=0))
    j1 = _run(_variant(base, tmp_path / "j1.nc", job=1, start_time_idx=48))
    res = _open(_merge([j1, j0], tmp_path / "m.zarr", "jobs"))
    info = {j["job"]: j for j in res.attrs["jobs"]}
    assert [(j["job"], j["rebase"]) for j in res.attrs["jobs"]] == [(0, 0), (1, 48)]
    rows = _cat(res.rows("x"))
    for job, store in ((0, j0), (1, j1)):
        rebase = info[job]["rebase"]
        own = _cat(_open(store).rows("x"))
        m = rows["job"] == job
        assert m.sum() == own["g"].size >= 2
        clock = StatsClock(float.fromhex(info[job]["t_g0_hex"]), res.clock.dt,
                           res.clock.direction, res.clock.units, res.clock.calendar)
        assert_bitwise(rows["time"][m], clock.time(rows["g"][m] - rebase, rows["frac"][m]),
                       f"job {job}: time")
        assert_bitwise(rows["g"][m] - rebase, own["g"], f"job {job}: g")
        assert_bitwise(rows["time"][m], own["time"], f"job {job}: time of its own store")
    assert rows["time"][rows["job"] == 1].min() > 48 * 3600.0


# ---------------------------------------------------------------------------
# Age and calendar day
# ---------------------------------------------------------------------------

def test_calendar_day_from_cohort_and_age(tmp_path):
    k = np.arange(3)
    base = synth.case_2d_config(tmp_path, n_particles=3, n_steps=48, n_time=62,
                                statistics=AGES, n_pulses=2, pulse_interval=86400.0)
    res = _open(_run(base))                     # releases at the midnights of Jan 31 and Feb 1
    ds = res.items["ca"]
    rt = ds["release_time"].values
    assert rt.tolist() == [0.0, 86400.0]
    day = res.calendar_day("ca")
    assert day.dims == ("cohort", "age") and day.dtype == np.int64
    assert day.values.tolist() == [[20010131, 20010201, 20010202],
                                   [20010201, 20010202, 20010203]]
    by_day = defaultdict(int)
    for c in range(2):
        for a in range(3):
            by_day[int(day.values[c, a])] += int(ds["count"].values[c, a])
    tw = res.items["tw"]
    twin = dict(zip(tw["window"].values.tolist(), tw["count"].values.tolist()))
    assert len(twin) == 3 and all(v > 0 for v in twin.values())
    assert {d: n for d, n in by_day.items() if n} == twin
    assert int(ds["outside"]) == int(tw["outside"]) == 0
    for name in ("age_interval_start", "age_interval_end"):
        assert ds[name].dims == ("cohort", "age"), name
        assert ds[name].attrs["units"] == res.clock.units, name
        assert ds[name].attrs["calendar"] == res.clock.calendar, name
    assert_bitwise(ds["age_interval_start"].values, rt[:, None] + k[None, :] * 86400.0, "start")
    assert_bitwise(ds["age_interval_end"].values, rt[:, None] + (k[None, :] + 1) * 86400.0,
                   "end")
    with pytest.raises(ValueError, match="window") as err:
        res.calendar_day("ca10")
    assert "10" in str(err.value)
    noon = _open(_run(_variant(base, tmp_path / "noon.nc", start_time_idx=12)))
    dn = noon.items["ca"]
    assert dn["release_time"].values.tolist() == [43200.0, 129600.0]
    with pytest.raises(ValueError, match="window") as err:
        noon.calendar_day("ca")
    assert "cohort 0" in str(err.value) and "midnight" in str(err.value)
    assert_bitwise(dn["age_interval_start"].values,
                   dn["release_time"].values[:, None] + k[None, :] * 86400.0, "noon start")
    assert_bitwise(dn["age_interval_end"].values,
                   dn["release_time"].values[:, None] + (k[None, :] + 1) * 86400.0, "noon end")
    with pytest.raises(ValueError, match="window"):
        res.calendar_day("tw")                  # no cohort and age dims


def test_calendar_day_refused_in_a_backward_run(tmp_path):
    k = np.arange(3)
    cfg = synth.case_2d_config(tmp_path, n_particles=3, n_steps=4, n_time=50, statistics=AGES,
                               time_dir=-1.0, start_time_idx=48)
    res = _open(_run(cfg))                      # released at the midnight of Feb 2
    ds = res.items["ca"]
    rt = ds["release_time"].values
    assert rt.tolist() == [172800.0]
    # age runs backward in time: bin k spans release_time - k*w ... - (k + 1)*w
    assert_bitwise(ds["age_interval_start"].values, rt[:, None] - k[None, :] * 86400.0, "start")
    assert_bitwise(ds["age_interval_end"].values, rt[:, None] - (k[None, :] + 1) * 86400.0,
                   "end")
    with pytest.raises(ValueError, match="backward.*window"):
        res.calendar_day("ca")


# ---------------------------------------------------------------------------
# Generations
# ---------------------------------------------------------------------------

def test_reads_only_the_latest_complete_generation(tmp_path, monkeypatch):
    import zarr
    from kelp.statistics import store as sstore
    section = {"items": [{"name": "x", "type": "crossings", "by": ["line"],
                          "per_particle": True, "log": True,
                          "lines": {"inline": [{"name": "cap", "coords": CAP}]}}]}
    cfg = synth.case_2d_config(tmp_path, n_particles=4, n_steps=8, statistics=section,
                               checkpoint_freq=5)
    _kill_at(monkeypatch, "snapshot", 2)        # the final generation, after its rows
    with pytest.raises(_Kill):
        _run(cfg)
    monkeypatch.setattr(sstore, "_fault", lambda p: None)
    store = tmp_path / "out_stats.zarr"
    assert sstore.complete_generations(str(store)) == [1]
    assert (store / "gen_000002" / "dense").is_dir()
    assert sorted(os.listdir(store / "rows" / "x")) == ["p00000001", "p00000002", "zarr.json"]
    on_disk = zarr.open_group(str(store / "rows" / "x" / "p00000002"), mode="r")
    assert np.asarray(on_disk["g"][...]).tolist() == [6]          # generation 2's crossing
    res = _open(store)
    assert res.generation == 1 and res.attrs["covered_steps"] == [0, 4]
    listed = sstore.read_record(str(store), 1)["rows"]["x"]
    assert [e[0] for e in listed] == ["p00000001"]
    got = _cat(res.rows("x"))
    part = zarr.open_group(str(store / "rows" / "x" / "p00000001"), mode="r")
    assert sorted(got) == sorted(list(part.array_keys()) + ["time"])
    for c in part.array_keys():
        assert_bitwise(got[c], np.asarray(part[c][...]), c)
    assert got["g"].tolist() == [3]
    assert res.table("x")["last_covered_step"].values.tolist() == [4] * 4
    with pytest.raises(ValueError, match="generation 2"):
        _open(store, generation=2)


def test_no_complete_generation_refused(tmp_path, monkeypatch):
    section = {"grids": GRID,
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    cfg = synth.case_2d_config(tmp_path, n_particles=2, n_steps=3, statistics=section)
    _kill_at(monkeypatch, "tables", 1)
    with pytest.raises(_Kill):
        _run(cfg)
    store = tmp_path / "out_stats.zarr"
    assert (store / "gen_000001" / "dense").is_dir()
    with pytest.raises(ValueError, match="no complete generation"):
        _open(store)
    (tmp_path / "empty.zarr").mkdir()
    with pytest.raises(ValueError, match="no complete generation"):
        _open(tmp_path / "empty.zarr")


def test_store_of_a_newer_format_refused(daily, tmp_path):
    import shutil
    import zarr
    store = tmp_path / "newer.zarr"
    shutil.copytree(daily["whole"], store)
    zarr.open_group(str(store), mode="r+").attrs["kelp_statistics_format"] = 3
    with pytest.raises(ValueError, match=r"statistics store .*newer\.zarr: kelp_statistics_format 3: the store "
                                         r"was written by a newer KELP version that reads format 3; this "
                                         r"version reads formats 1 and 2\. A newer KELP version is needed to "
                                         r"read it"):
        _open(store)
    zarr.open_group(str(store), mode="r+").attrs["kelp_statistics_format"] = "x"
    with pytest.raises(ValueError, match=r"kelp_statistics_format 'x' is not a format of the statistics store; "
                                         r"this version reads formats 1 and 2"):
        _open(store)


def test_public_name():
    src = str(Path(kelp.__file__).resolve().parents[1])
    env = dict(os.environ)
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code = (
        "import sys, kelp.statistics\n"
        "print('kelp.tracking' in sys.modules)\n"
        "from kelp.statistics import open_statistics\n"
        "print(open_statistics.__module__)\n"
        "print('kelp.tracking' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                         text=True, check=True).stdout.splitlines()
    assert out == ["False", "kelp.statistics.read", "False"], out
