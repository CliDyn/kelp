"""``time.max_age_days`` in the merges of statistics stores and in the
trajectory key of a groups file (synthetic 2-D forcing only).

Jobs of one experiment may each set their own maximum particle age (a
release cut by the end of the forcing retires its particles earlier): a
``jobs`` merge accepts inputs that all set ``time.max_age_days`` with
different values, because the expiry layout of every item (the ``expired``
entries, the budget's fifth status, the end code 3) depends only on whether
the key is set.  An input with the key and one without it stay refused, and
``shards`` and ``legs`` merges, which join parts of one run, still require the
same value.  The trajectory key of a groups file counts a set maximum age as
"set" whatever its value, so a groups file written from the jobs-merged store
serves the second pass of every job; a run without the key keeps the key it
had.
"""
from __future__ import annotations

import copy
import dataclasses
import json
import warnings

import numpy as np
import pytest

from kelp.core.config import TimeConfig
from tests import _stats_synth as synth
from tests import test_statistics_compat_time_keys as tck
from tests import test_statistics_merge as tsm
from tests._bitwise import assert_bitwise

DT = 3600.0
P = 6
#: Maximum ages (steps) of the two jobs; each expires inside its own run.
AGE_A, AGE_B = 3, 5
#: The second job starts this many records after the first.
START_B = 6
#: Counts by cell and day, a budget by day (its status axis carries
#: ``expired``), regions with first entries and the row log (exit cause
#: ``expired``), crossings of a cap the first particle reaches three steps
#: after its release (so the job with the shorter age sees no crossing), and
#: the end record.
SECTION = {
    "grids": tsm.GRID,
    "headroom": {"particles": 4 * P, "steps": 40},
    "windows": {"d": {"every": "1D"}},
    "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 4.5, 3.0, 7.0],
                                              "east": [4.5, 7.0, 3.0, 7.0]}}},
    "end_record": True,
    "items": [
        {"name": "n", "type": "counts", "by": ["cell", "window"], "grid": "g", "window": "d"},
        {"name": "b", "type": "budget", "by": ["window"], "window": "d"},
        {"name": "r", "type": "regions", "labels": "reg", "first_entries": True, "log": True},
        {"name": "x", "type": "crossings", "by": ["line"], "per_particle": True, "log": True,
         "lines": {"inline": [{"name": "cap", "coords": tsm.CAP}]}},
    ],
}


def _days(steps: int) -> float:
    return steps * DT / 86400.0


@pytest.fixture(scope="module")
def two_jobs(tmp_path_factory):
    """Two jobs of one experiment on the 2-D case: job 0 from record 0 for 6
    steps with a maximum age of 3 steps, job 1 from record 6 for 8 steps with
    a maximum age of 5 steps.  Returns ``(base configuration, store of job 0,
    store of job 1, directory)``."""
    tmp = tmp_path_factory.mktemp("max_age_jobs")
    base = synth.case_2d_config(tmp, n_particles=P, n_steps=6, n_time=START_B + 8 + 4,
                                statistics=SECTION, max_age_days=_days(AGE_A))
    a = tsm._run(tsm._variant(base, tmp / "a.nc", job=0))
    b = tsm._run(tsm._variant(base, tmp / "b.nc", job=1, start_time_idx=START_B, n_steps=8,
                              max_age_days=_days(AGE_B)))
    return base, a, b, tmp


def _positions(coords, dim, n_from, n_to):
    """The index in the merged store of every index of ``dim`` of an input,
    matched by the dim's coordinate values."""
    keys_in = tsm._index_keys(coords[0], dim, n_from)
    keys_out = tsm._index_keys(coords[1], dim, n_to)
    at = {k: i for i, k in enumerate(keys_out)}
    assert all(k in at for k in keys_in), f"the {dim} coordinates of an input are not merged"
    return np.array([at[k] for k in keys_in], dtype=np.int64)


def _assert_dense_is_the_sum(merged, inputs):
    """Every dense array of ``merged`` equals the sum of the inputs' arrays,
    each placed by its coordinate values."""
    gm = tsm._gen(merged)
    gins = [tsm._gen(p) for p in inputs]
    for item, arrays in gm["dense"].items():
        for name, (arr_m, dims) in arrays.items():
            total = np.zeros_like(arr_m)
            for g in gins:
                arr, dims_i = g["dense"][item][name]
                assert tuple(dims_i) == tuple(dims), (item, name)
                if not dims:
                    total = total + arr
                    continue
                idx = [_positions((g["coords"][item], gm["coords"][item]), d,
                                  arr.shape[ax], arr_m.shape[ax])
                       for ax, d in enumerate(dims)]
                np.add.at(total, np.ix_(*idx), arr)
            assert_bitwise(arr_m, total, f"{item}.{name}")


def _assert_tables_concatenated(merged, inputs):
    """Every table of ``merged`` is the inputs' tables one after the other
    (job 0 first), the job key added and each step column moved by its job's
    rebase where its rule holds (``count``: the table's count > 0;
    ``nonneg``: the value >= 0)."""
    from kelp.statistics.base import SET_TABLE, table_class
    from kelp.statistics.records import SET_STEP_RULES

    gm = tsm._gen(merged)
    gins = [tsm._gen(p) for p in inputs]
    rebase = {int(j["job"]): int(j["rebase"]) for j in tsm._root(merged)["jobs"]}
    types = {it["name"]: it["type"] for it in SECTION["items"]}
    assert set(gm["tables"]) == {SET_TABLE, "r", "x"}
    for item, cols in gm["tables"].items():
        sizes = [next(iter(g["tables"][item].values()))[0].shape[0] for g in gins]
        assert cols["job"][0].tolist() == sum(([j] * n for j, n in enumerate(sizes)), [])
        cls = None if item == SET_TABLE else table_class(item, types[item], context="test")
        for name, (got, _dims) in cols.items():
            if name in ("job", "last_covered_step"):
                continue
            rule = SET_STEP_RULES.get(name) if cls is None else cls.table_step_rule(name)
            parts = []
            for j, g in enumerate(gins):
                a = g["tables"][item][name][0]
                if rule is not None and rebase[j] and np.issubdtype(a.dtype, np.integer):
                    has = (g["tables"][item]["count"][0] > 0) if rule == "count" else (a >= 0)
                    a = np.where(has, a + np.asarray(rebase[j], dtype=a.dtype), a)
                parts.append(a)
            assert_bitwise(got, np.concatenate(parts), f"tables {item}.{name}")


def test_jobs_with_different_max_ages_merge(two_jobs):
    """Two jobs with maximum ages of 3 and 5 steps, each retiring its
    particles inside its own run, merge: every dense array is the sum of the
    inputs, the tables and the event rows are the inputs' one after the
    other, and the merged compatibility record keeps one input's text."""
    _base, a, b, tmp = two_jobs
    ga, gb = tsm._gen(a), tsm._gen(b)
    # each job retired its particles, and the two maximum ages differ in effect
    statuses = list(ga["coords"]["b"]["status"][0])
    assert statuses[-1] == "expired"
    assert int(ga["dense"]["b"]["count"][0][:, -1].sum()) > 0
    assert int(gb["dense"]["b"]["count"][0][:, -1].sum()) > 0
    assert int(ga["dense"]["x"]["count"][0].sum()) == 0
    assert int(gb["dense"]["x"]["count"][0].sum()) == 1

    merged = tsm._merge([a, b], tmp / "m_dense.zarr", "jobs")
    _assert_dense_is_the_sum(merged, [a, b])
    _assert_tables_concatenated(merged, [a, b])
    for item in ("r", "x"):
        rows = tsm._rows(merged, item)
        ra, rb = tsm._rows(a, item), tsm._rows(b, item)
        n_a = len(next(iter(ra.values()))) if ra else 0
        n_b = len(next(iter(rb.values()))) if rb else 0
        assert rows["job"].tolist() == [0] * n_a + [1] * n_b, item
    ages = {json.loads(tsm._root(p)["compat"]["run"]["text"])["time"]["max_age_days"]
            for p in (a, b)}
    kept = json.loads(tsm._root(merged)["compat"]["run"]["text"])["time"]["max_age_days"]
    assert ages == {_days(AGE_A), _days(AGE_B)} and kept in ages


@pytest.mark.parametrize("order", ["set_first", "unset_first"])
def test_jobs_with_and_without_max_age_refused(tmp_path, order):
    """A job that sets ``time.max_age_days`` and one that does not are
    refused by a jobs merge, the message naming the key, in either order."""
    ins, kw = tck._pair(tmp_path, "jobs", TimeConfig(max_age_days=_days(AGE_A)), None)
    if order == "unset_first":
        ins = ins[::-1]
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"run\.time\.max_age_days"):
        tsm._merge(ins, out, "jobs", **kw)
    assert not out.exists()


@pytest.mark.parametrize("kind", ["shards", "legs"])
def test_shards_and_legs_with_different_max_ages_refused(tmp_path, kind):
    """Shards and legs join parts of one run: different values of
    ``time.max_age_days`` are refused, the message naming the key."""
    ins, kw = tck._pair(tmp_path, kind, TimeConfig(max_age_days=_days(AGE_A)),
                        TimeConfig(max_age_days=_days(AGE_B)))
    out = tmp_path / "m.zarr"
    with pytest.raises(ValueError, match=r"run\.time\.max_age_days"):
        tsm._merge(ins, out, kind, **kw)
    assert not out.exists()


def _record(max_age_days=None):
    """A compatibility record of fixed text (no file paths or times) whose
    ``run.time`` holds the job window keys and, when given, the maximum age."""
    time = {"start_time_idx": 0, "end_time_idx": None, "n_steps": 6,
            "on_exhausted": "stop", "num_runs": 1, "run_interval": 0, "n_pulses": 1,
            "pulse_interval": 0.0, "start_date": None, "duration_days": None}
    if max_age_days is not None:
        time["max_age_days"] = max_age_days
    run = {"mode": {"Fdrift2D": True, "Fdrift3D": False, "sample_vars": []},
           "numerics": {"dt": DT, "integrator": "rk2", "sample_interp": "linear"},
           "mesh": {"type": "fesom2"}, "data": {"ncinput": "vel.nc"}, "time": time}
    resolved = {"dt": DT, "integrator": "rk2", "kelp_version": "1.2.0"}
    data_stat = {"mesh": ["fesom.mesh.diag.nc", 1000, 0.0]}

    def text(obj):
        return {"text": json.dumps(obj, sort_keys=True, separators=(",", ":"))}
    return {"run": text(run), "resolved": text(resolved), "data_stat": text(data_stat)}


#: The trajectory key of ``_record()`` (no maximum age), as computed before a
#: set maximum age was counted as "set": a record without the key keeps it.
KEY_WITHOUT_MAX_AGE = "c067008693ba975553869add722639a8b0df17b79e0533d68e99b137e95ee6c8"


def test_groups_key_ignores_the_value_of_max_age():
    """Records that differ only in the value of ``time.max_age_days`` have
    one trajectory key; a set and an unset maximum age differ; the key of a
    record without it is the pinned digest."""
    from kelp.statistics.groups import trajectory_key

    k3, k5 = trajectory_key(_record(_days(3))), trajectory_key(_record(_days(5)))
    unset = trajectory_key(_record())
    assert k3 == k5
    assert k3 != unset
    assert unset == KEY_WITHOUT_MAX_AGE
    # the job window keys still drop out with the maximum age set
    other = _record(_days(5))
    run = json.loads(other["run"]["text"])
    run["time"].update(start_time_idx=6, n_steps=8)
    other["run"]["text"] = json.dumps(run, sort_keys=True, separators=(",", ":"))
    assert trajectory_key(other) == k3
    # the key reads its record without changing it
    rec = _record(_days(3))
    before = copy.deepcopy(rec)
    trajectory_key(rec)
    assert rec == before


@pytest.mark.parametrize("job", [0, 1])
def test_second_pass_of_a_job_with_another_max_age_accepts_the_groups_file(two_jobs, job):
    """A groups file written from the jobs-merged store of two jobs with
    different maximum ages serves the second pass of each job: the run is
    not refused as written for another flow setup, and it counts by group."""
    from kelp.statistics.analysis import write_groups
    from kelp.statistics.config import parse_statistics
    from kelp.statistics.read import open_statistics

    base, a, b, tmp = two_jobs
    merged = tmp / f"m_groups_{job}.zarr"
    if not merged.exists():
        tsm._merge([a, b], merged, "jobs")
    gpath = tmp / f"groups_{job}.nc"
    write_groups(str(gpath), open_statistics(str(merged)),
                 np.array([0, 1] * P, dtype=np.int32))
    sec = {"job": job, "groups": {"file": str(gpath), "var": "group"},
           "grids": tsm.GRID, "trajectories": "none",
           "items": [{"name": "c", "type": "counts", "by": ["cell", "group"], "grid": "g"}]}
    cfg = tsm._variant(base, tmp / f"second_{job}.nc")
    cfg = dataclasses.replace(cfg, statistics=parse_statistics(sec, tmp))
    if job == 1:
        cfg = dataclasses.replace(cfg, time=dataclasses.replace(
            cfg.time, start_time_idx=START_B, n_steps=8, max_age_days=_days(AGE_B)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        store = tsm._run(cfg)
    g = tsm._gen(store)
    assert int(g["dense"]["c"]["count"][0].sum()) > 0
