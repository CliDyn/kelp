"""Per-pulse runs merged with ``concat_statistics --kind jobs`` against one
pulsed run (synthetic 2-D forcing only).

The campaign shape: one particle cloud per pulse, each pulse its own run
(``n_pulses`` 1, its own ``time.start_date``, ``time.max_age_days``), each run
split into particle shards (``utils/split_seeds.py``), each shard cut by a wall
budget into legs and resumed.  The legs of a shard are merged with ``--kind
legs``, the shards of a pulse with ``--kind shards``, the pulses with ``--kind
jobs``.  No diffusion and no stochastic beaching, so the particles are
independent and the jobs merge must equal one run with ``time.release_dates``
= the three start dates wherever ``docs/statistics.md`` §8 promises equality.

* Three pulses on the hourly grid, one day apart, across the month boundary
  (2001-01-31, 02-01, 02-02); the same ten seeds in every pulse; maximum age
  1.5 days (36 steps); each pulse runs 40 steps, so every particle expires (or
  leaves the domain) inside its own run, and the runs end at different steps
  of the common grid (39, 63, 87).
* The wall budget is the leg driver of the campaign templates
  (``tests/_stats_chain.py``) with its clock stubbed, one chunk per process
  run; the legs of the three pulses end at different steps, one of them
  exactly at the expiry step 36.
* Per job by definition (§3, §9): the censoring step of every table row
  (``last_covered_step``, the job's own last step) and the cohort
  denominators ``steps_in_window_cohort`` (the job's own covered steps from
  the release on).
* The ``budget`` item differs from the pulsed run on the steps a job does not
  cover (``not_released`` before its start, every status after its end), as
  §8 states; the case with equal ends pins the counts inside each job's
  coverage and the row sum per job.
"""
from __future__ import annotations

import datetime as _dt
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest
import yaml

from tests import _stats_chain as chain
from tests import _stats_synth as synth
from tests import test_statistics_merge as tsm
from tests._bitwise import assert_bitwise

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "utils") not in sys.path:
    sys.path.insert(0, str(REPO / "utils"))

DT = 3600.0
#: Steps between two pulses (one day).
PULSE_STEP = 24
PULSE_DATES = ("2001-01-31T00:00", "2001-02-01T00:00", "2001-02-02T00:00")
MAX_AGE_DAYS = 1.5
MAX_AGE_STEPS = 36
#: Steps of each pulse run: the maximum age plus four steps.
PER_PULSE_STEPS = 40
#: Steps of the pulsed run: up to the end of the last pulse.
REF_STEPS = 2 * PULSE_STEP + PER_PULSE_STEPS
#: Hourly records of the forcing (more than the pulsed run reads).
N_TIME = 96
#: Ten seeds; eight cross the section lines and the region edges and expire at
#: age 36 steps, the two at the east edge leave the domain before that.
SEEDS: Tuple[Tuple[float, float], ...] = (
    (3.95, 4.10), (4.05, 4.65), (4.15, 5.20), (4.35, 5.75), (4.65, 4.30),
    (4.85, 4.95), (5.05, 5.55), (5.35, 4.50), (6.88, 4.70), (6.92, 5.30),
)
N_SEEDS = len(SEEDS)
N_EXIT = 2
GRID = {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}}
LINES = [{"name": "m42", "coords": [[4.2, 3.2], [4.2, 6.8]]},
         {"name": "m50", "coords": [[5.0, 3.2], [5.0, 6.8]]}]
#: Snapshot ages (days): 12, 24 and 36 steps, all inside every pulse run.
SNAP_AGES = [0.5, 1.0, 1.5]
#: Budget item name and its status order (with the maximum age).
BUDGET = "fates"
STATUSES = ["not_released", "alive", "beached", "outside", "expired"]
#: Leg length of the leg driver per pulse: the cuts fall at steps 20, 36
#: (the expiry step) and 30.
LEG_EVERY = (20, 36, 30)


def _campaign_section(*, job: int = 0) -> Dict[str, Any]:
    """Calendar-month and day windows, release-time cohorts, presence counts,
    snapshots with positions, a budget by status, regions with first entries
    and the row log, section crossings with the summary and the row log, and
    the end record."""
    return {
        "job": int(job),
        "headroom": {"particles": 3 * N_SEEDS, "steps": REF_STEPS},
        "grids": GRID,
        "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 4.5, 3.0, 7.0],
                                                  "mid": [4.5, 5.5, 3.0, 7.0],
                                                  "east": [5.5, 7.0, 3.0, 7.0]}}},
        "windows": {"day": {"every": "1D"}, "month": {"every": "1M"}},
        "cohorts": {"by": ["release_time"]},
        "end_record": True,
        "trajectories": "none",
        "items": [
            {"name": "presence", "type": "counts", "by": ["cell", "window", "cohort"],
             "grid": "g", "window": "month"},
            {"name": "snap", "type": "snapshots", "by": ["cell", "cohort"], "grid": "g",
             "ages_days": list(SNAP_AGES), "per_particle": True},
            {"name": BUDGET, "type": "budget", "by": ["window", "cohort"], "window": "day"},
            {"name": "regions", "type": "regions", "labels": "reg", "by": ["cohort"],
             "first_entries": True, "log": True},
            {"name": "sections", "type": "crossings", "by": ["line", "window"],
             "window": "day", "per_particle": True, "log": True,
             "lines": {"inline": [dict(x) for x in LINES]}},
        ],
    }


def _small_section(*, job: int = 0, headroom: bool = True) -> Dict[str, Any]:
    """One counts item: the cheap section of the refusal runs."""
    sec: Dict[str, Any] = {"job": int(job), "grids": GRID, "trajectories": "none",
                           "items": [{"name": "n", "type": "counts", "by": ["cell"],
                                      "grid": "g"}]}
    if headroom:
        sec["headroom"] = {"particles": 3 * N_SEEDS, "steps": REF_STEPS}
    return sec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_base(root: Path, statistics: Dict[str, Any]) -> Path:
    """Mesh, time-varying 2-D forcing, the ten seeds and a base YAML file."""
    import xarray as xr

    root.mkdir(parents=True, exist_ok=True)
    seeds = root / "pulse_seeds.dat"
    seeds.write_text("".join(f"{lon:.6f} {lat:.6f}\n" for lon, lat in SEEDS), encoding="utf-8")
    base = synth.case_2d_yaml(root, name="base.yaml", n_steps=REF_STEPS, n_time=N_TIME,
                              inicloud=str(seeds), max_age_days=MAX_AGE_DAYS,
                              statistics=statistics)
    # a flow that changes in time, so pulses released on different dates take
    # different paths (still deterministic)
    vel = root / "vel.nc"
    with xr.open_dataset(vel, decode_times=False) as ds:
        data = ds.load()
    nt, ne = int(data.sizes["time"]), int(data.sizes["elem"])
    t = np.arange(nt, dtype=np.float64)
    u = 0.30 + 0.05 * np.sin(2.0 * np.pi * t / 24.0)
    v = 0.08 * np.cos(2.0 * np.pi * t / 36.0)
    data["u"] = (("time", "elem"), np.broadcast_to(u[:, None], (nt, ne)).copy())
    data["v"] = (("time", "elem"), np.broadcast_to(v[:, None], (nt, ne)).copy())
    data.to_netcdf(vel)
    return base


def _variant(base: Path, out_yaml: Path, *, time: Optional[Dict[str, Any]] = None,
             time_drop: Sequence[str] = (), data: Optional[Dict[str, Any]] = None,
             numerics: Optional[Dict[str, Any]] = None,
             statistics: Optional[Dict[str, Any]] = None) -> Path:
    """A copy of the YAML file ``base`` with fields replaced."""
    doc = yaml.safe_load(base.read_text(encoding="utf-8"))
    for k in time_drop:
        doc["time"].pop(k, None)
    for sec, kv in (("time", time), ("data", data), ("numerics", numerics)):
        if kv:
            doc.setdefault(sec, {}).update(kv)
    if statistics:
        doc["statistics"].update(statistics)
    out_yaml.parent.mkdir(parents=True, exist_ok=True)
    out_yaml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return out_yaml


def _run(cfg_yaml: Path) -> Path:
    """``run_tracking`` on a YAML file; the path of its statistics store."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking

    cfg = load_config(str(cfg_yaml))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(cfg)
    p = Path(cfg.data.output_path)
    return p.with_name(f"{p.stem}_stats.zarr")


def _split(seeds: Path, outdir: Path) -> Tuple[List[Path], Path]:
    from split_seeds import split_seeds

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        files = split_seeds(seeds, 2, outdir=outdir)
    return [Path(f) for f in files], outdir / "shards_meta.npz"


def _concat(kind: str, out: Path, inputs: Sequence[Path], *,
            manifest: Optional[Path] = None) -> Path:
    """``utils/concat_statistics.py`` through its command-line entry point."""
    from concat_statistics import main as concat_main

    argv = ["--kind", kind, str(out), *(str(p) for p in inputs)]
    if manifest is not None:
        argv += ["--manifest", str(manifest)]
    assert concat_main(argv) == 0, f"concat_statistics --kind {kind} failed"
    return out


def _budget_cut_shard(cfg_yaml: Path, workdir: Path, every: int, monkeypatch) -> Path:
    """One shard of a pulse through the leg driver: each process run stops on
    its wall budget after one chunk of ``every`` steps, the next resumes from
    the newest restart; the legs merged with ``--kind legs``."""
    seg, rst = workdir / "seg", workdir / "rst"
    n_legs = -(-PER_PULSE_STEPS // every)
    for _ in range(n_legs):
        with monkeypatch.context() as m:
            chain.exec_driver(cfg_yaml, seg, rst, every=every, budget_s=chain.budget_stop(m, 1))
    legs = sorted(seg.glob("stats_*.zarr"))
    starts = [int(p.stem.split("_")[1]) for p in legs]
    assert starts == list(range(0, PER_PULSE_STEPS, every)), starts
    assert len(legs) >= 2
    return _concat("legs", workdir / "legs_merged.zarr", legs)


def _day_key(t_s: float) -> int:
    d = _dt.datetime(2001, 1, 31) + _dt.timedelta(seconds=float(t_s))
    return d.year * 10000 + d.month * 100 + d.day


def _step_ends_per_day(g0: int, g1: int, days: Sequence[int]) -> List[int]:
    """Step ends of the steps ``g0 .. g1`` (common grid, t_g0 at 2001-01-31)
    per calendar day ``days``: step g ends at ``(g + 1) * dt``."""
    keys = [_day_key((g + 1) * DT) for g in range(g0, g1 + 1)]
    return [keys.count(d) for d in days]


def _without_item(item: str):
    """A ``read_generation`` that leaves one dense item out."""
    orig = tsm._gen

    def gen(path, n=None):
        g = orig(path, n)
        for key in ("dense", "coords", "item_attrs"):
            g[key] = {k: v for k, v in g[key].items() if k != item}
        return g
    return gen


def _job_map(job, particle):
    return np.asarray(job, dtype=np.int64) * N_SEEDS + np.asarray(particle, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. Three budget-cut, sharded pulse runs -> legs -> shards -> jobs, against
#    one pulsed run
# ---------------------------------------------------------------------------

def test_three_pulse_jobs_equal_one_pulsed_run(tmp_path, monkeypatch):
    """Everything but the budget item equals the pulsed run bit for bit
    (dense arrays aligned on their coordinates, item attributes, covered steps
    per window, canonical event rows, every table but the per-job ``job`` and
    ``last_covered_step``); the budget's ``alive`` counts are equal, its other
    statuses follow each job's own coverage; the per-job quantities carry the
    job's own steps."""
    from kelp.statistics import open_statistics
    from kelp.statistics.analysis import positions_at_age, stays

    base = _make_base(tmp_path / "base", _campaign_section())
    shard_files, manifest = _split(tmp_path / "base" / "pulse_seeds.dat", tmp_path / "shards")
    assert len(shard_files) == 2

    ref = _run(_variant(base, tmp_path / "ref" / "ref.yaml",
                        time={"start_date": PULSE_DATES[0], "n_steps": REF_STEPS,
                              "release_dates": list(PULSE_DATES)},
                        time_drop=("n_pulses",),
                        data={"output_path": str(tmp_path / "ref" / "ref.nc")}))

    pulses: List[Path] = []
    for job, (start, every) in enumerate(zip(PULSE_DATES, LEG_EVERY)):
        shards = []
        for s, sf in enumerate(shard_files):
            wd = tmp_path / f"p{job}_s{s}"
            cy = _variant(base, wd / "run.yaml",
                          time={"start_date": start, "n_steps": PER_PULSE_STEPS},
                          data={"inicloud": str(sf), "output_path": str(wd / "out.zarr")},
                          statistics={"job": job})
            shards.append(_budget_cut_shard(cy, wd, every, monkeypatch))
        pulses.append(_concat("shards", tmp_path / f"pulse_{job}.zarr", shards[::-1],
                              manifest=manifest))
    merged = _concat("jobs", tmp_path / "jobs.zarr", [pulses[2], pulses[0], pulses[1]])

    got, want = open_statistics(str(merged)), open_statistics(str(ref))
    days = [20010131, 20010201, 20010202, 20010203]

    # -- the merge: jobs on the first job's step grid, each with its own steps
    assert got.attrs["merged_kind"] == "jobs"
    assert got.attrs["n_particles_total"] == 3 * N_SEEDS
    assert [(j["job"], j["rebase"], j["covered_steps"]) for j in got.attrs["jobs"]] == [
        (k, k * PULSE_STEP, [0, PER_PULSE_STEPS - 1]) for k in range(3)]

    # -- the reference exercises every item (not a degenerate comparison)
    assert want.items["presence"]["window"].values.tolist() == [200101, 200102]
    assert want.items[BUDGET]["window"].values.tolist() == days
    assert want.items["presence"]["release_step"].values.tolist() == [0, 24, 48]
    # end record: 0 alive, 2 outside, 3 expired
    assert np.bincount(want.table("_set")["end_status"].values, minlength=4).tolist() == [
        0, 0, 3 * N_EXIT, 3 * (N_SEEDS - N_EXIT)]
    snap = want.items["snap"]
    assert snap["count"].sum(("cell", "cohort")).values.tolist() == [3 * (N_SEEDS - N_EXIT)] * 3
    assert snap["ended"].sel(end_state="outside").sum().item() == 3 * 3 * N_EXIT
    assert int(want.items["sections"]["count"].sum()) > 0
    assert int(want.items["regions"]["entries"].sum()) > 0
    assert int(want.items["regions"]["open_stays"].sum()) == 0

    # -- 1. every item but the budget: bit for bit (stores compared raw); the
    # event rows below, as the regions rows have a two-column subkey
    with monkeypatch.context() as m:
        m.setattr(tsm, "_gen", _without_item(BUDGET))
        m.setattr(tsm, "_rows", lambda path, item, chunk_rows=None: {})
        tsm.assert_stores_equal(merged, ref, particle_map=_job_map)
    gw = tsm._gen(ref)
    assert sorted(gw["dense"]) == sorted([BUDGET, "presence", "regions", "sections", "snap"])
    assert sorted(gw["tables"]) == ["_set", "regions", "sections", "snap"]
    assert sorted(gw["record"]["rows"]) == ["regions", "sections"]
    for item in gw["record"]["rows"]:
        rg, rw = tsm._rows(merged, item), tsm._rows(ref, item)
        assert rw and rw["g"].size > 0, item
        rg["particle"] = _job_map(rg.pop("job"), rg["particle"])
        sub = gw["record"]["streams"][item]["subkey"]
        sub = [sub] if isinstance(sub, str) else list(sub)
        order = np.lexsort(tuple([rg["ordinal"], rg["g"]] + [rg[k] for k in reversed(sub)]
                                 + [rg["particle"]]))
        rg = {c: v[order] for c, v in rg.items()}
        assert sorted(rg) == sorted(rw), item
        for c in rw:
            assert_bitwise(rg[c], rw[c], f"rows {item}.{c}")

    # -- 2. the budget: alive equal; the other statuses only on each job's steps
    bg, bw = got.items[BUDGET], want.items[BUDGET]
    assert bg["status"].values.tolist() == bw["status"].values.tolist() == STATUSES
    assert bg["window"].values.tolist() == days
    assert_bitwise(bg["count"].sel(status="alive").values,
                   bw["count"].sel(status="alive").values, "budget.alive")
    assert_bitwise(bg["steps_in_window"].values, bw["steps_in_window"].values,
                   "budget.steps_in_window")
    # cohort denominators: the job's own steps from the release on (merged)
    # against the run's steps from the release on (pulsed run)
    sic_g = bg["steps_in_window_cohort"].values
    sic_w = bw["steps_in_window_cohort"].values
    for c in range(3):
        r = c * PULSE_STEP
        assert sic_g[:, c].tolist() == _step_ends_per_day(r, r + PER_PULSE_STEPS - 1, days), c
        assert sic_w[:, c].tolist() == _step_ends_per_day(r, REF_STEPS - 1, days), c
    # per cohort, the merged budget closes on its own denominators
    np.testing.assert_array_equal(bg["count"].sum("status").values, N_SEEDS * sic_g)
    # not_released: none in the jobs (each starts at its release); in the
    # pulsed run every particle of a later pulse until its release step
    assert int(bg["count"].sel(status="not_released").sum()) == 0
    nr_w = bw["count"].sel(status="not_released").values
    for c in range(3):
        before = _step_ends_per_day(0, c * PULSE_STEP - 1, days) if c else [0] * len(days)
        assert nr_w[:, c].tolist() == [N_SEEDS * n for n in before], c
    # the pulsed run's global identity: every particle at every step end
    np.testing.assert_array_equal(bw["count"].sum(("status", "cohort")).values,
                                  3 * N_SEEDS * bw["steps_in_window"].values)
    # after its job's end a cohort is not counted (pulsed run: expired / outside)
    assert int(bg["count"].sel(window=20010202, cohort=0).sum()) == 0
    assert int(bw["count"].sel(window=20010202, cohort=0, status="expired")) \
        == (N_SEEDS - N_EXIT) * 24

    # -- 3. per-job censoring of the tables: the job's own last step
    want_last = np.repeat(np.array([k * PULSE_STEP + PER_PULSE_STEPS - 1 for k in range(3)],
                                   dtype=np.int64), N_SEEDS)
    for name in ("_set", "snap", "sections"):
        tg, tw = got.table(name), want.table(name)
        np.testing.assert_array_equal(tg["job"].values, np.repeat(np.arange(3), N_SEEDS))
        np.testing.assert_array_equal(tg["last_covered_step"].values, want_last)
        np.testing.assert_array_equal(tw["last_covered_step"].values,
                                      np.full(3 * N_SEEDS, REF_STEPS - 1))

    # -- 4. post-run readers on the merged store give the pulsed run's answers
    sg, sw = stays(got, "regions"), stays(want, "regions")
    np.testing.assert_array_equal(_job_map(sg["job"], sg["particle"]), sw["particle"])
    for k in ("region", "entry_n", "exit_n", "cause", "duration_days", "censored"):
        assert_bitwise(np.asarray(sg[k]), np.asarray(sw[k]), f"stays.{k}")
    for age in SNAP_AGES:
        pg, pw = positions_at_age(got, "snap", age), positions_at_age(want, "snap", age)
        for v in ("lon", "lat", "state"):
            assert_bitwise(pg[v].values, pw[v].values, f"positions_at_age({age}).{v}")


# ---------------------------------------------------------------------------
# 2. The budget item in a jobs merge: each job counts inside its own coverage
# ---------------------------------------------------------------------------

def test_budget_of_jobs_counts_each_job_inside_its_coverage(tmp_path):
    """Two jobs with the same end on the common grid (8 steps apart), a budget
    item only, against the combined ``release_dates`` run (§8): the merged
    budget counts each job's particles only at the step ends that job covers,
    so it lacks the combined run's ``not_released`` particle-steps before the
    second job's start (10 particles x 8 step ends) and agrees everywhere else;
    the row sum per cohort is the job's particles times its covered step ends:
    merged 10 x 16 + 10 x 8 = 240 particle-steps against 20 x 16 = 320."""
    from kelp.statistics import open_statistics

    section = {"headroom": {"particles": 2 * N_SEEDS, "steps": 16}, "trajectories": "none",
               "windows": {"day": {"every": "1D"}}, "cohorts": {"by": ["release_time"]},
               "items": [{"name": BUDGET, "type": "budget", "by": ["window", "cohort"],
                          "window": "day"}]}
    base = _make_base(tmp_path / "base", section)
    dates = ["2001-01-31T00:00", "2001-01-31T08:00"]
    a = _run(_variant(base, tmp_path / "a.yaml", time={"start_date": dates[0], "n_steps": 16},
                      data={"output_path": str(tmp_path / "a.nc")}, statistics={"job": 0}))
    b = _run(_variant(base, tmp_path / "b.yaml", time={"start_date": dates[1], "n_steps": 8},
                      data={"output_path": str(tmp_path / "b.nc")}, statistics={"job": 1}))
    whole = _run(_variant(base, tmp_path / "w.yaml",
                          time={"start_date": dates[0], "n_steps": 16, "release_dates": dates},
                          time_drop=("n_pulses",), data={"output_path": str(tmp_path / "w.nc")}))
    merged = _concat("jobs", tmp_path / "m.zarr", [a, b])
    got, want = open_statistics(str(merged)), open_statistics(str(whole))
    cg, cw = got.items[BUDGET]["count"], want.items[BUDGET]["count"]
    # the steps and the alive counts match the combined run
    assert got.items[BUDGET]["steps_in_window"].values.tolist() == [16]
    assert_bitwise(cg.sel(status="alive").values, cw.sel(status="alive").values, "alive")
    assert int(cw.sel(status="not_released").sum()) == N_SEEDS * 8
    assert int(cg.sel(status="not_released").sum()) == 0
    # every status but not_released is bit for bit the combined run's
    others = [s for s in cw["status"].values.tolist() if s != "not_released"]
    assert_bitwise(cg.sel(status=others).values, cw.sel(status=others).values,
                   "budget.count without not_released")
    # the row-sum identity per job coverage: cohort k = job k, its particles
    # times the step ends its job covers (job 0: 16, job 1: 8)
    assert int(cg.sel(cohort=0).sum()) == N_SEEDS * 16
    assert int(cg.sel(cohort=1).sum()) == N_SEEDS * 8
    assert int(cg.sum()) == N_SEEDS * 16 + N_SEEDS * 8 == 240
    # the combined run: every particle at every step end of the window
    assert int(cw.sum()) == 2 * N_SEEDS * 16 == 320
    assert int(cw.sel(cohort=1).sum()) == N_SEEDS * 16


# ---------------------------------------------------------------------------
# 3. Open stays censored at each job's own last step
# ---------------------------------------------------------------------------

def test_open_stays_censored_at_each_jobs_last_step(tmp_path):
    """Jobs that stop before the particles expire leave open stays;
    ``analysis.stays`` measures each from its entry to ``last_covered_step +
    1`` of the stay's own job (§9)."""
    from kelp.statistics import open_statistics
    from kelp.statistics.analysis import stays

    section = {"headroom": {"particles": 2 * N_SEEDS, "steps": 48}, "trajectories": "none",
               "grids": GRID,
               "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 4.5, 3.0, 7.0],
                                                         "mid": [4.5, 5.5, 3.0, 7.0],
                                                         "east": [5.5, 7.0, 3.0, 7.0]}}},
               "items": [{"name": "regions", "type": "regions", "labels": "reg",
                          "log": True}]}
    base = _make_base(tmp_path / "base", section)
    j0 = _run(_variant(base, tmp_path / "j0.yaml",
                       time={"start_date": PULSE_DATES[0], "n_steps": 10},
                       data={"output_path": str(tmp_path / "j0.nc")}, statistics={"job": 0}))
    j1 = _run(_variant(base, tmp_path / "j1.yaml",
                       time={"start_date": PULSE_DATES[1], "n_steps": 18},
                       data={"output_path": str(tmp_path / "j1.nc")}, statistics={"job": 1}))
    res = open_statistics(str(_concat("jobs", tmp_path / "m.zarr", [j1, j0])))
    assert int(res.items["regions"]["open_stays"].sum()) > 0
    st = stays(res, "regions")
    is_open = st["exit_n"] < 0
    assert is_open.any() and np.all(st["censored"][is_open])
    assert set(np.asarray(st["job"])[is_open].tolist()) == {0, 1}
    # job 0 covers steps 0..9, job 1 steps 24..41 of the common grid
    censor = np.where(np.asarray(st["job"]) == 0, 10, PULSE_STEP + 18)
    want = (censor - np.asarray(st["entry_n"])) * DT / 86400.0
    assert_bitwise(np.asarray(st["duration_days"])[is_open], want[is_open], "open stay days")


# ---------------------------------------------------------------------------
# 4. What a jobs merge refuses (§8)
# ---------------------------------------------------------------------------

def test_jobs_merge_refusals(tmp_path):
    """Refused before any output, each with the merge's message: another
    forcing file, another ``dt``, another or a missing ``time.max_age_days``,
    another ``data.time_averaging``, a half-second ``t_g0`` (``mean`` on
    15-second records), a duplicate ``statistics.job``, merged particles above
    the inputs' headroom, a jobs-merged store as input; with hand-written
    stores: a non-whole-second ``t_g0`` or ``dt``, a ``t_g0`` off the step
    grid, another epoch, no calendar axis.  Two ``mean`` jobs on hourly records
    (whole-second ``t_g0``) merge."""
    import xarray as xr
    from kelp.statistics.merge import concat_statistics

    def refused(inputs: Sequence[Path], match: str, tag: str) -> str:
        out = tmp_path / f"refused_{tag}.zarr"
        with pytest.raises(ValueError, match=match) as exc:
            concat_statistics([str(p) for p in inputs], str(out), kind="jobs")
        msg = str(exc.value)
        assert msg.startswith("statistics merge (--kind jobs):"), msg
        assert not out.exists(), out
        return msg

    base = _make_base(tmp_path / "base", _small_section())

    def job(name: str, k: int, start: Optional[str] = PULSE_DATES[0], n: int = 6,
            base_yaml: Path = base, **kw) -> Path:
        time = dict(kw.pop("time", {}), n_steps=n)
        if start is not None:
            time["start_date"] = start
        return _run(_variant(base_yaml, base_yaml.parent / f"{name}.yaml", time=time,
                             data=dict(kw.pop("data", {}),
                                       output_path=str(base_yaml.parent / f"{name}.nc")),
                             statistics={"job": k}, **kw))

    j0 = job("j0", 0)
    j1 = job("j1", 1, PULSE_DATES[1])

    other = tmp_path / "base" / "vel_copy.nc"
    shutil.copy2(tmp_path / "base" / "vel.nc", other)
    refused([j0, job("j1_file", 1, PULSE_DATES[1], data={"ncinput": str(other)})],
            r"differ in run\.data\.ncinput", "file")
    refused([j0, job("j1_dt", 1, PULSE_DATES[1], numerics={"dt": 1800.0})],
            r"differ in run\.numerics\.dt", "dt")
    refused([j0, job("j1_age", 1, PULSE_DATES[1], time={"max_age_days": 2.0})],
            r"differ in run\.time\.max_age_days", "max_age")
    refused([j0, job("j1_noage", 1, PULSE_DATES[1], time_drop=("max_age_days",))],
            r"differ in run\.time\.max_age_days", "no_max_age")
    m0 = job("m0", 0, None, time={"start_time_idx": 0}, time_drop=("start_date",),
             data={"time_averaging": "mean"})
    m1 = job("m1", 1, None, time={"start_time_idx": 24}, time_drop=("start_date",),
             data={"time_averaging": "mean"})
    refused([j0, m1], r"differ in run\.data\.time_averaging", "mean_vs_instant")
    assert _concat("jobs", tmp_path / "ok_mean.zarr", [m0, m1]).is_dir()
    refused([j0, job("j1_dup", 0, PULSE_DATES[1])], r"same job key 0", "duplicate_job")
    refused([_concat("jobs", tmp_path / "j01.zarr", [j0, j1]), job("j2", 2, PULSE_DATES[2])],
            r"jobs-merged store; a jobs merge is the last step", "jobs_of_jobs")

    # merged particles above the scope of single-pulse runs without headroom
    nh = _make_base(tmp_path / "nohr", _small_section(headroom=False))
    refused([job("h0", 0, base_yaml=nh), job("h1", 1, PULSE_DATES[1], base_yaml=nh)],
            r"headroom: particles:.*20.*10", "headroom")

    # time_averaging: mean on 15-second records: the first step starts half a
    # record early, t_g0 = -7.5 s
    with xr.open_dataset(tmp_path / "base" / "vel.nc", decode_times=False) as src:
        odd = src.isel(time=slice(0, 20)).load()
    odd = odd.assign_coords(time=("time", np.arange(20, dtype=np.float64) * 15.0,
                                  {"units": "seconds since 2001-01-31 00:00:00",
                                   "calendar": "proleptic_gregorian"}))
    odd_nc = tmp_path / "base" / "vel_15s.nc"
    odd.to_netcdf(odd_nc)
    odd_kw = dict(time_drop=("start_date", "max_age_days"), numerics={"dt": 15.0})
    o0 = job("o0", 0, None, n=4, time={"start_time_idx": 0},
             data={"ncinput": str(odd_nc), "time_averaging": "mean"}, **odd_kw)
    o1 = job("o1", 1, None, n=4, time={"start_time_idx": 4},
             data={"ncinput": str(odd_nc), "time_averaging": "mean"}, **odd_kw)
    refused([o0, o1], r"t_g0 = -7\.5.*whole seconds", "half_second_t_g0")

    # stores written by hand
    hand = tsm.HAND
    ha = tsm._hand_store(tmp_path, "h1.zarr", dict(hand, job=0))
    refused([ha, tsm._hand_store(tmp_path, "h2.zarr", dict(hand, job=1), t_g0=1800.5)],
            r"t_g0 = 1800\.5.*whole seconds", "fraction_t_g0")
    refused([tsm._hand_store(tmp_path, "h3.zarr", dict(hand, job=0), dt=3600.5),
             tsm._hand_store(tmp_path, "h4.zarr", dict(hand, job=1), t_g0=3600.5, dt=3600.5)],
            r"dt = 3600\.5.*whole seconds", "fraction_dt")
    refused([ha, tsm._hand_store(tmp_path, "h5.zarr", dict(hand, job=1), t_g0=1800.0)],
            r"not a whole, non-negative number of steps", "off_grid")
    refused([ha, tsm._hand_store(tmp_path, "h6.zarr", dict(hand, job=1), t_g0=3600.0,
                                 epoch=("seconds since 2001-01-02 00:00:00",
                                        "proleptic_gregorian"))],
            r"differ in time_units", "epoch")
    refused([tsm._hand_store(tmp_path, "h7.zarr", dict(hand, job=0), epoch=None),
             tsm._hand_store(tmp_path, "h8.zarr", dict(hand, job=1), t_g0=3600.0, epoch=None)],
            r"no calendar time axis", "no_calendar")


# ---------------------------------------------------------------------------
# 5. The job command: kelp run --resume --max-wall
# ---------------------------------------------------------------------------

def test_kelp_run_resume_max_wall_one_pulse(tmp_path):
    """The job command of the campaign on a one-pulse configuration."""
    from kelp.cli.main import main as cli_main

    base = _make_base(tmp_path / "base", _small_section())
    cfg = _variant(base, tmp_path / "run.yaml",
                   time={"start_date": PULSE_DATES[0], "n_steps": 6},
                   data={"output_path": str(tmp_path / "out.zarr")})
    assert cli_main(["run", str(cfg), "--resume", "--max-wall", "55m"]) == 0
