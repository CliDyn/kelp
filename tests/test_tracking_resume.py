"""``run_tracking`` in resume mode: the checkpoint, the resumed call, the wall budget.

A run in resume mode (``numerics.resume: auto`` or ``numerics.max_wall_minutes``
set) writes one standalone restart file as its checkpoint: the trajectory
records flushed, the statistics generation committed, then the restart renamed
into place.  A later call continues from it at global step ``S = step_i + 1``
with the stored clock (``restart_sim_time``, ``restart_t_g0``) and appends to
the same trajectory and statistics stores.  A job cut by its wall budget and
resumed any number of times gives the stores and the final restart of the uncut
run, bit for bit; a changed run or stores of another run are refused before any
byte of output changes.

The cuts are made by replacing ``kelp.resume.WallBudget.should_stop`` with a
rule that stops after the listed global steps.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

#: A counts item on the 0.5-degree cells of the synthetic mesh.
GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
ITEM_N = {"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}
ITEM_M = {"name": "m", "type": "counts", "by": ["cell"], "grid": "g"}


def _stats(**top):
    out = {"grids": GRID, "items": [dict(ITEM_N)]}
    out.update(top)
    return out


def _cfg(tmp, **kw):
    """The 2-D case in resume mode (``resume: auto``, a 60 min budget)."""
    kw.setdefault("resume", "auto")
    kw.setdefault("max_wall_minutes", 60.0)
    return synth.case_2d_config(tmp, **kw)


def _run(cfg, **kw):
    """One job: ``run_tracking`` on a copy of ``cfg`` (a job loads its config
    afresh; ``run_tracking`` resolves ``numerics.dt`` in place)."""
    from kelp.tracking import run_tracking
    return run_tracking(copy.deepcopy(cfg), **kw)


def _replace(cfg, section, **kw):
    out = copy.deepcopy(cfg)
    setattr(out, section, dataclasses.replace(getattr(out, section), **kw))
    return out


@pytest.fixture
def cuts(monkeypatch):
    """The global steps after which a job stops on its budget."""
    import kelp.resume
    holder: set = set()
    monkeypatch.setattr(kelp.resume.WallBudget, "should_stop",
                        lambda self, g: int(g) in holder)
    return holder


def _restart_of(cfg) -> Path:
    if cfg.statistics is not None:
        return _stats_restart(cfg)
    out = Path(cfg.data.output_path)
    return out.with_name(out.stem + "_restart.nc")


def _stats_restart(cfg) -> Path:
    from kelp.statistics.config import check_destinations
    d = check_destinations(cfg.statistics, [cfg.data.output_path], checkpointing=True)[0]
    return Path(d.restart)


def _stats_store(cfg) -> Path:
    from kelp.statistics.config import check_destinations
    d = check_destinations(cfg.statistics, [cfg.data.output_path], checkpointing=True)[0]
    return Path(d.store)


def _outputs(cfg):
    paths = [Path(cfg.data.output_path), _restart_of(cfg)]
    if cfg.statistics is not None:
        paths.append(_stats_store(cfg))
    return paths


def _hashes(paths):
    """{path: sha256} of every file of the given files and trees."""
    out = {}
    for p in paths:
        p = Path(p)
        if p.is_file():
            out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        elif p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file():
                    out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


def _mtimes(paths):
    out = {}
    for p in paths:
        p = Path(p)
        files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
        for f in files:
            out[str(f)] = os.stat(f).st_mtime_ns
    return out


def _move(paths, dest: Path):
    dest.mkdir(parents=True, exist_ok=True)
    for p in paths:
        if Path(p).exists():
            shutil.move(str(p), str(dest / Path(p).name))


def _norm(v):
    if isinstance(v, np.ndarray):
        return ("arr", str(v.dtype), v.tobytes().hex())
    if isinstance(v, np.generic):
        return ("scalar", str(v.dtype), v.tobytes().hex())
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, float) and np.isnan(v):
        return "nan"
    return v


def _read_store(path, skip_attrs=()):
    """(global attributes, {name: (attributes, raw data)}) of a trajectory
    store or a restart file."""
    path = str(path)
    out = {}
    if path.endswith(".zarr"):
        import zarr
        g = zarr.open_group(path, mode="r")
        gattrs = {k: _norm(v) for k, v in dict(g.attrs).items() if k not in skip_attrs}
        for name in g.array_keys():
            a = g[name]
            out[name] = ({k: _norm(v) for k, v in dict(a.attrs).items()},
                         np.asarray(a[...]))
        return gattrs, out
    import netCDF4
    with netCDF4.Dataset(path, "r") as ds:
        gattrs = {k: _norm(ds.getncattr(k)) for k in ds.ncattrs() if k not in skip_attrs}
        for name, var in ds.variables.items():
            var.set_auto_maskandscale(False)
            out[name] = ({k: _norm(var.getncattr(k)) for k in var.ncattrs()},
                         np.array(var[...]))
    return gattrs, out


def _assert_same(got, want, skip_attrs=()):
    ga, va = _read_store(got, skip_attrs)
    gb, vb = _read_store(want, skip_attrs)
    assert ga == gb
    assert sorted(va) == sorted(vb)
    for name in vb:
        assert va[name][0] == vb[name][0], name
        assert_bitwise(va[name][1], vb[name][1], name)


def _cut_jobs(cfg, cuts, steps, **kw):
    """Run jobs until one ends without a budget stop; the budget flags."""
    cuts.clear()
    cuts.update(steps)
    flags = []
    for _ in range(len(steps) + 2):
        recs = _run(cfg, **kw)
        flags.append(recs[0].stopped_by_budget if recs else None)
        if not flags[-1]:
            break
    return flags


def _uncut_then_cut(tmp_path, cfg, cuts, steps, **kw):
    """The uncut run's outputs moved to ``tmp_path/ref``, then the cut jobs
    on the same inputs; returns the budget flags of the cut jobs."""
    cuts.clear()
    recs = _run(cfg, **kw)
    assert [r.stopped_by_budget for r in recs] == [False]
    _move(_outputs(cfg), tmp_path / "ref")
    return _cut_jobs(cfg, cuts, steps, **kw)


def _assert_equals_ref(tmp_path, cfg):
    out = Path(cfg.data.output_path)
    _assert_same(out, tmp_path / "ref" / out.name)
    rs = _restart_of(cfg)
    _assert_same(rs, tmp_path / "ref" / rs.name, skip_attrs=("restart_statistics",))


# ---------------------------------------------------------------------------
# cut and resumed = uncut
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("integrator,ext,interp", [("euler", ".nc", False),
                                                   ("rk2", ".zarr", True)],
                         ids=["euler-nc-discrete", "rk2-zarr-interp"])
def test_budget_stop_then_resume_equals_uncut(tmp_path, cuts, integrator, ext, interp):
    """Cuts after the global steps 2 and 5 of 9: three jobs, the first two
    stopped by the budget; the trajectory store and the final restart equal
    the uncut run's bit for bit.  Red on the source before the resume path
    (``run_tracking`` takes no budget, nothing continues: every job starts
    at step 0)."""
    cfg = _cfg(tmp_path, ext=ext, n_steps=9, integrator=integrator, temporal_interp=interp)
    flags = _uncut_then_cut(tmp_path, cfg, cuts, {2, 5})
    assert flags == [True, True, False]
    _assert_equals_ref(tmp_path, cfg)
    from kelp.writers import load_restart
    r = load_restart(str(_restart_of(cfg)))
    assert r["step_i"] == 8 and r["run_complete"] is True and r["n_records"] == 9


def test_budget_stop_with_statistics_equals_uncut(tmp_path, cuts):
    """The same with a statistics section and periodic checkpoints
    (``checkpoint_freq: 2``): the trajectory store, the final restart (but
    its statistics meta) and the store's single complete generation
    contents equal the uncut run's."""
    cfg = _cfg(tmp_path, n_steps=9, statistics=_stats(), checkpoint_freq=2)
    flags = _uncut_then_cut(tmp_path, cfg, cuts, {2, 4})
    assert flags == [True, True, False]
    _assert_equals_ref(tmp_path, cfg)
    from kelp.statistics.store import complete_generations, read_generation
    store = _stats_store(cfg)
    ref = tmp_path / "ref" / store.name
    gens = complete_generations(str(store))
    assert len(gens) == 1
    got = read_generation(str(store), gens[-1])
    want = read_generation(str(ref), complete_generations(str(ref))[-1])
    for part in ("dense", "coords", "tables"):
        assert sorted(got[part]) == sorted(want[part]), part
        for name in want[part]:
            assert sorted(got[part][name]) == sorted(want[part][name]), (part, name)
            for key, (arr, dims) in want[part][name].items():
                assert got[part][name][key][1] == dims, (part, name, key)
                assert_bitwise(got[part][name][key][0], arr, f"{part}.{name}.{key}")
    assert got["record"]["covered_steps"] == want["record"]["covered_steps"]


def test_resume_mode_does_not_change_data(tmp_path):
    """The uncut resume-mode store equals a plain run without the keys
    (``checkpoint_freq: 0``) on every variable; the attributes are equal but
    ``kelp_run_record``.  A plain run writes no restart and no
    ``kelp_run_record``."""
    plain = synth.case_2d_config(tmp_path / "a", n_steps=9)
    _run(plain)
    cfg = _cfg(tmp_path / "b", n_steps=9)
    _run(cfg)
    a, b = Path(plain.data.output_path), Path(cfg.data.output_path)
    _assert_same(b, a, skip_attrs=("kelp_run_record",))
    ga, _ = _read_store(a)
    gb, vb = _read_store(b)
    assert "kelp_run_record" not in ga and "kelp_run_record" in gb
    assert not any(k.startswith("restart_") for k in vb)
    assert not _restart_of(plain).exists() and _restart_of(cfg).exists()


def test_resume_clock_exact_non_integer_dt(tmp_path, cuts):
    """``dt = 1000.1`` s, interpolated (Euler, time-varying node velocities),
    start on record 1, cut after global step 3: the labels and positions
    equal the uncut run bit for bit.  The case discriminates: the clock a
    resume rebuilt as ``t_start + S*dt*direction`` (no stored ``sim_time``
    and ``t_g0``) gives another origin and another ``sim_time`` (asserted
    first); that mutant turns the store comparison red."""
    dt, t_start, S = 1000.1, synth.FILE_DT, 4
    acc = t_start
    for _ in range(S):
        acc += dt
    mutant_t_g0 = (t_start + S * dt) - S * dt
    assert acc != t_start + S * dt
    assert mutant_t_g0 != t_start
    assert any(mutant_t_g0 + (g + 1) * dt != t_start + (g + 1) * dt for g in range(S, 9))
    cfg = _cfg(tmp_path, n_steps=9, n_time=6, integrator="euler", temporal_interp=True,
               dt=dt, start_time_idx=1, node_velocity=True)
    flags = _uncut_then_cut(tmp_path, cfg, cuts, {S - 1})
    assert flags == [True, False]
    _assert_equals_ref(tmp_path, cfg)


@pytest.mark.parametrize("case", ["backward-interp", "backward-discrete",
                                  "cycle-interp", "cycle-discrete"])
def test_backward_and_cycle(tmp_path, cuts, case):
    """A backward run with a cut, and ``on_exhausted: cycle`` with a cut
    right at the forcing seam (4 records, the step after the cut starts on
    the period): both equal the uncut run."""
    interp = case.endswith("interp")
    kw = dict(integrator="rk2" if interp else "euler", temporal_interp=interp)
    if case.startswith("backward"):
        cfg = _cfg(tmp_path, n_steps=9, n_time=11, start_time_idx=10, time_dir=-1, **kw)
        steps = {3}
    else:
        cfg = _cfg(tmp_path, n_steps=9, n_time=4, on_exhausted="cycle", **kw)
        steps = {3, 6}
    flags = _uncut_then_cut(tmp_path, cfg, cuts, steps)
    assert flags[-1] is False and all(flags[:-1])
    _assert_equals_ref(tmp_path, cfg)


def test_output_freq_cut_between_records(tmp_path, cuts):
    """``output_freq: 2``, cut after global step 4 (5 steps done, 2 records):
    the restart says 2 records, the second job reopens the store there, and
    the result equals the uncut run."""
    from kelp.writers import load_restart
    cfg = _cfg(tmp_path, n_steps=9, output_freq=2, ext=".zarr")
    cuts.clear()
    _run(cfg)
    _move(_outputs(cfg), tmp_path / "ref")
    cuts.update({4})
    assert _run(cfg)[0].stopped_by_budget is True
    r = load_restart(str(_restart_of(cfg)))
    assert r["step_i"] == 4 and r["n_records"] == 2 and r["run_complete"] is False
    assert _run(cfg)[0].stopped_by_budget is False
    _assert_equals_ref(tmp_path, cfg)


def test_last_step_never_budget_exit(tmp_path, monkeypatch):
    """A budget that is always exhausted stops after every step but the
    last: 9 steps take 9 jobs, budget stops on jobs 1-8 only; each budget
    stop prints the line with the steps done and the warning of a budget
    too small for the run."""
    import kelp.resume
    monkeypatch.setattr(kelp.resume.WallBudget, "should_stop", lambda self, g: True)
    cfg = _cfg(tmp_path, n_steps=9)
    flags = [_run(cfg)[0].stopped_by_budget for _ in range(9)]
    assert flags == [True] * 8 + [False]
    from kelp.writers import load_restart
    r = load_restart(str(_restart_of(cfg)))
    assert r["step_i"] == 8 and r["run_complete"] is True


def test_budget_line(tmp_path, cuts, capsys):
    """The budget stop prints one line naming the last global step, the
    steps done, the checkpoint and the exit code; fewer than 10 steps in the
    job add the warning of a too small budget."""
    cfg = _cfg(tmp_path, n_steps=9)
    cuts.update({2})
    _run(cfg)
    out = capsys.readouterr().out
    rs = _restart_of(cfg)
    line = [ln for ln in out.splitlines() if "wall budget reached" in ln]
    assert len(line) == 1, out
    assert line[0].startswith(
        f"resume: wall budget reached after global step 2 (steps done 3 of 9, 3 this job); "
        f"checkpoint {rs}; run again to continue (exit 75)")
    assert "too small" in line[0]
    _run(cfg)
    out = capsys.readouterr().out
    assert f"resume: continuing from {rs} at step 3 (steps done 3 of 9)" in out


def test_exhausted_in_later_job_marks_complete(tmp_path, cuts):
    """``time.n_steps`` past the end of the forcing under ``stop``, cut after
    the last executable step: the next job runs no step, returns a record
    without ``stopped_by_budget``, marks the restart complete, and leaves the
    statistics store with one complete generation (the base removed)."""
    from kelp.statistics.store import complete_generations
    from kelp.writers import load_restart
    cfg = _cfg(tmp_path, n_steps=8, n_time=5, statistics=_stats())
    cuts.clear()
    _run(cfg)
    r = load_restart(str(_restart_of(cfg)))
    last = r["step_i"]
    assert last < 7 and r["run_complete"] is True
    _move(_outputs(cfg), tmp_path / "ref")
    cuts.update({last})
    assert _run(cfg)[0].stopped_by_budget is True
    assert load_restart(str(_restart_of(cfg)))["run_complete"] is False
    recs = _run(cfg)
    assert len(recs) == 1 and recs[0].stopped_by_budget is False
    r = load_restart(str(_restart_of(cfg)))
    assert r["run_complete"] is True and r["step_i"] == last
    assert len(complete_generations(str(_stats_store(cfg)))) == 1
    _assert_equals_ref(tmp_path, cfg)


def test_unmarked_final_checkpoint_marked(tmp_path, monkeypatch):
    """``mark_restart_complete`` killed once at the end of the run: the next
    job marks the final checkpoint and returns ``[]`` without opening or
    reopening a writer."""
    import kelp.writers
    real = kelp.writers.mark_restart_complete
    calls = []

    def _killed(path):
        calls.append(path)
        if len(calls) == 1:
            raise KeyboardInterrupt("killed")
        return real(path)

    monkeypatch.setattr(kelp.writers, "mark_restart_complete", _killed)
    cfg = _cfg(tmp_path, n_steps=4)
    with pytest.raises(KeyboardInterrupt):
        _run(cfg)
    from kelp.writers import TrajectoryWriter, load_restart
    rs = _restart_of(cfg)
    r = load_restart(str(rs))
    assert r["step_i"] == 3 and r["run_complete"] is False

    def _no(*a, **k):
        raise AssertionError("a writer was opened")

    monkeypatch.setattr(TrajectoryWriter, "reopen", _no)
    monkeypatch.setattr(TrajectoryWriter, "open", _no)
    assert _run(cfg) == []
    assert load_restart(str(rs))["run_complete"] is True
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# refusals before any output
# ---------------------------------------------------------------------------

def _change(case, cfg, tmp_path, monkeypatch):
    """The changed config of a refusal case (and its side effects)."""
    if case == "dt":
        return _replace(cfg, "numerics", dt=1800.0), "numerics.dt"
    if case == "seed":
        out = copy.deepcopy(cfg)
        out.numerics.diffusion = dataclasses.replace(out.numerics.diffusion, seed=7)
        return out, "diffusion.seed"
    if case == "output_freq":
        return _replace(cfg, "numerics", output_freq=3), "numerics.output_freq"
    if case == "forcing_touched":
        st = os.stat(cfg.data.ncinput)
        os.utime(cfg.data.ncinput, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        return cfg, "data_stat.data.ncinput"
    if case == "version":
        import kelp
        monkeypatch.setattr(kelp, "__version__", "0.0.0-other")
        return cfg, "kelp_version"
    if case == "num_runs":
        return _replace(cfg, "time", num_runs=2, run_interval=1), "num_runs"
    if case == "generation_removed":
        from kelp.writers import load_restart
        meta = load_restart(str(_restart_of(cfg)))["statistics"]["meta"]
        store = _stats_store(cfg)
        shutil.rmtree(store / f"gen_{int(meta['generation']):06d}", ignore_errors=True)
        for p in store.glob("gen_*"):
            shutil.rmtree(p)
        return cfg, "generation"
    if case == "foreign_store":
        plain = synth.case_2d_config(tmp_path / "plain", n_steps=9, statistics=_stats())
        _run(plain)
        out = Path(cfg.data.output_path)
        out.unlink()
        shutil.copyfile(plain.data.output_path, out)
        return cfg, "kelp_run_record"
    raise AssertionError(case)


@pytest.mark.parametrize("case", ["dt", "seed", "output_freq", "forcing_touched", "version",
                                  "num_runs", "generation_removed", "foreign_store"])
def test_refusals_before_output(tmp_path, cuts, monkeypatch, case):
    """After one cut job, a changed run (or changed stores) is refused with
    a ``ValueError`` naming the key, and no byte of the stores changes."""
    cfg = _cfg(tmp_path, n_steps=9, statistics=_stats())
    cuts.update({2})
    assert _run(cfg)[0].stopped_by_budget is True
    changed, key = _change(case, cfg, tmp_path, monkeypatch)
    before = _hashes(_outputs(cfg))
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        _run(changed)
    assert _hashes(_outputs(cfg)) == before


def test_no_destination_refused(tmp_path):
    """Resume mode with neither a trajectory path nor a statistics section is
    refused before the mesh is read."""
    cfg = _cfg(tmp_path, n_steps=4)
    cfg.data = dataclasses.replace(cfg.data, output_path="")
    with pytest.raises(ValueError, match="needs a destination"):
        _run(cfg)


def test_n_steps_below_one_refused(tmp_path):
    """Resume mode refuses a run of no step (``time.duration_days`` shorter
    than one ``dt``) before any output."""
    cfg = _cfg(tmp_path, n_steps=4)
    cfg.time = dataclasses.replace(cfg.time, n_steps=None, start_time_idx=None,
                                   start_date="2001-01-31T00:00:00", duration_days=0.01)
    with pytest.raises(ValueError, match="time.n_steps"):
        _run(cfg)
    assert not Path(cfg.data.output_path).exists()
    assert not _restart_of(cfg).exists()


def test_trajectory_only_restart_path(tmp_path, cuts):
    """Without statistics the checkpoint is ``out_restart.nc`` beside the
    trajectory store, written at ``checkpoint_freq`` and at the budget stop;
    the store holds no ``restart_*`` variables."""
    from kelp.writers import load_restart
    cfg = _cfg(tmp_path, n_steps=9, checkpoint_freq=3)
    assert _restart_of(cfg) == tmp_path / "out_restart.nc"
    cuts.update({4})
    assert _run(cfg)[0].stopped_by_budget is True
    r = load_restart(str(tmp_path / "out_restart.nc"))
    assert r["step_i"] == 4 and r["statistics"] is None
    _, v = _read_store(cfg.data.output_path)
    assert not any(k.startswith("restart_") for k in v)
    assert _run(cfg)[0].stopped_by_budget is False
    _, v = _read_store(cfg.data.output_path)
    assert not any(k.startswith("restart_") for k in v)


def test_resume_never_overwrites(tmp_path, cuts, monkeypatch):
    """With a budget and ``resume: never`` a second job starts fresh: the
    stale restart is removed before the store is created, and the store is
    rewritten from step 0 (it equals the uncut run)."""
    cfg = _cfg(tmp_path, n_steps=9, resume="never")
    _run(cfg)
    _move(_outputs(cfg), tmp_path / "ref")
    cuts.update({2})
    assert _run(cfg)[0].stopped_by_budget is True
    rs = _restart_of(cfg)
    assert rs.exists()
    cuts.clear()
    from kelp.writers import TrajectoryWriter
    real_open = TrajectoryWriter.open

    def _open(self):
        assert not rs.exists(), "the stale restart is still there"
        return real_open(self)

    monkeypatch.setattr(TrajectoryWriter, "open", _open)
    assert _run(cfg)[0].stopped_by_budget is False
    _assert_equals_ref(tmp_path, cfg)


# ---------------------------------------------------------------------------
# a complete run submitted again, the run record's sections
# ---------------------------------------------------------------------------

def test_auto_dt_complete_run_resubmitted_no_work(tmp_path, monkeypatch):
    """``numerics.dt: null`` and ``time.n_steps`` past the forcing under
    ``stop``: the run completes; submitted again it returns ``[]`` before the
    reader is asked for (no mesh read), no store or restart is touched
    (mtimes), and ``kelp info`` says ``run complete``."""
    import xarray as xr
    cfg = _cfg(tmp_path, n_steps=8, n_time=5, dt=None, statistics=_stats())
    assert _run(cfg)[0].stopped_by_budget is False
    before = _mtimes(_outputs(cfg))
    import kelp.tracking

    def _no_reader(*a, **k):
        raise AssertionError("the mesh is read")

    monkeypatch.setattr(kelp.tracking, "get_reader", _no_reader)
    assert _run(cfg) == []
    assert _mtimes(_outputs(cfg)) == before
    from kelp.cli.main import _info_resume
    with xr.open_dataset(cfg.data.ncinput) as ds:
        lines = _info_resume(copy.deepcopy(cfg), ds)
    assert lines[-1].strip() == "state:           run complete (exit 0 without work)"


def _outputs_change(case, cfg):
    if case == "item":
        st = copy.deepcopy(cfg)
        from kelp.statistics.config import parse_statistics
        st.statistics = parse_statistics(
            {"grids": GRID, "items": [dict(ITEM_N), dict(ITEM_M)]},
            Path(cfg.data.output_path).parent)
        return st, {}, "outputs.statistics"
    if case == "trajectories":
        st = copy.deepcopy(cfg)
        from kelp.statistics.config import parse_statistics
        st.statistics = parse_statistics(_stats(trajectories={"every_nth": 2}),
                                         Path(cfg.data.output_path).parent)
        return st, {}, "outputs.trajectories"
    if case == "particle_offset":
        return _replace(cfg, "data", particle_offset=6), {}, "particle_offset"
    if case == "temporal_interp":
        return cfg, {"temporal_interp": False}, "temporal_interp"
    raise AssertionError(case)


@pytest.mark.parametrize("case", ["item", "trajectories", "particle_offset",
                                  "temporal_interp"])
def test_complete_run_with_other_outputs_refused(tmp_path, case):
    """A complete run submitted again with another statistics item, another
    trajectory selection, another ``particle_offset`` or the temporal
    interpolation switched on the command line is refused with the key, and
    nothing changes."""
    cfg = _cfg(tmp_path, n_steps=4, statistics=_stats())
    _run(cfg)
    changed, kw, key = _outputs_change(case, cfg)
    before = _hashes(_outputs(cfg))
    with pytest.raises(ValueError, match=key.replace(".", r"\.")):
        _run(changed, **kw)
    assert _hashes(_outputs(cfg)) == before


def test_cut_run_with_other_sample_seed_refused(tmp_path, cuts):
    """A cut run resumed with another ``statistics.trajectories.seed`` is
    refused (``outputs.trajectories``)."""
    cfg = _cfg(tmp_path, n_steps=9, ext=".zarr",
               statistics=_stats(trajectories={"sample": 0.5, "seed": 1}))
    cuts.update({2})
    assert _run(cfg)[0].stopped_by_budget is True
    from kelp.statistics.config import parse_statistics
    changed = copy.deepcopy(cfg)
    changed.statistics = parse_statistics(_stats(trajectories={"sample": 0.5, "seed": 2}),
                                          tmp_path)
    before = _hashes(_outputs(cfg))
    with pytest.raises(ValueError, match=r"outputs\.trajectories"):
        _run(changed)
    assert _hashes(_outputs(cfg)) == before


# ---------------------------------------------------------------------------
# what is removed when, and the checkpoint layout
# ---------------------------------------------------------------------------

def _plain_stats_restart(tmp_path, cfg):
    """A restart at the run's restart path written by a run outside resume
    mode (statistics checkpoints, no run record)."""
    plain = synth.case_2d_config(tmp_path / "plain", n_steps=4, statistics=_stats(),
                                 checkpoint_freq=2)
    _run(plain)
    shutil.copyfile(_restart_of(plain), _restart_of(cfg))


@pytest.mark.parametrize("old", ["non_resume", "incomplete"])
def test_max_wall_without_resume_starts_fresh(tmp_path, old):
    """``--max-wall`` without ``--resume`` (``resume: never``) over a restart
    of a run outside resume mode, or over an incomplete file, starts fresh
    and writes its own complete checkpoint."""
    from kelp.writers import load_restart
    cfg = _cfg(tmp_path / "run", n_steps=4, statistics=_stats(), resume="never")
    rs = _restart_of(cfg)
    rs.parent.mkdir(parents=True, exist_ok=True)
    if old == "non_resume":
        _plain_stats_restart(tmp_path, cfg)
    else:
        rs.write_bytes(b"not a restart")
    (rs.parent / (rs.name + ".tmp123")).write_bytes(b"partial")
    assert _run(cfg)[0].stopped_by_budget is False
    r = load_restart(str(rs))
    assert r["run_complete"] is True and r["run_record"] is not None
    assert not list(rs.parent.glob(rs.name + ".tmp*"))


@pytest.mark.parametrize("resume", ["auto", "never"])
def test_preflight_refusal_keeps_the_restart(tmp_path, cuts, resume):
    """A statistics preflight refusal (``max_memory_gb`` far too small; not
    a run-defining key) leaves the old restart and the stores byte for
    byte as they were, with or without ``resume``."""
    cfg = _cfg(tmp_path, n_steps=9, statistics=_stats())
    cuts.update({2})
    assert _run(cfg)[0].stopped_by_budget is True
    from kelp.statistics.config import parse_statistics
    changed = _replace(cfg, "numerics", resume=resume)
    changed.statistics = parse_statistics(_stats(max_memory_gb=1e-9), tmp_path)
    before = _hashes(_outputs(cfg))
    with pytest.raises(ValueError, match="max_memory_gb"):
        _run(changed)
    assert _hashes(_outputs(cfg)) == before


def test_fresh_statistics_run_without_checkpoint_freq(tmp_path):
    """A fresh resume-mode run with statistics and ``checkpoint_freq: 0``
    writes its restart (with the statistics state) and completes."""
    from kelp.writers import load_restart
    cfg = _cfg(tmp_path, n_steps=4, statistics=_stats(), checkpoint_freq=0)
    assert _run(cfg)[0].stopped_by_budget is False
    r = load_restart(str(_restart_of(cfg)))
    assert r["run_complete"] is True and r["statistics"] is not None
    assert r["step_i"] == 3 and r["n_records"] == 4


def test_interp_restart_without_sim_time_refused(tmp_path, cuts):
    """An interpolated resume whose restart holds no ``restart_sim_time`` is
    refused (the exact clock is unknown)."""
    import netCDF4
    cfg = _cfg(tmp_path, n_steps=9)
    cuts.update({2})
    _run(cfg)
    with netCDF4.Dataset(str(_restart_of(cfg)), "a") as ds:
        ds.delncattr("restart_sim_time")
    with pytest.raises(ValueError, match="restart_sim_time"):
        _run(cfg)


def test_step_time_excludes_checkpoint(tmp_path, monkeypatch):
    """The step durations the budget is given leave out the time of a
    periodic checkpoint made in that step; every checkpoint's duration is
    given to the budget on its own.  The step loop reads a clock on which a
    step takes 0.25 s and a restart file 0.5 s, so compiling or a busy node
    change nothing."""
    from types import SimpleNamespace

    import kelp.resume
    import kelp.tracking
    import kelp.writers
    steps, ckpts = [], []
    monkeypatch.setattr(kelp.resume.WallBudget, "note_step",
                        lambda self, s: steps.append(s))
    monkeypatch.setattr(kelp.resume.WallBudget, "note_checkpoint",
                        lambda self, s: ckpts.append(s))
    now = [0.0]
    monkeypatch.setattr(kelp.tracking, "_time", SimpleNamespace(perf_counter=lambda: now[0]))

    def takes(module, name, seconds):
        real = getattr(module, name)

        def timed(*a, **kw):
            now[0] += seconds
            return real(*a, **kw)
        monkeypatch.setattr(module, name, timed)
    takes(kelp.tracking, "_step_direct", 0.25)
    takes(kelp.writers, "write_restart_file", 0.5)
    cfg = _cfg(tmp_path, n_steps=6, checkpoint_freq=2)
    _run(cfg)
    assert steps == [0.25] * 6
    assert ckpts == [0.5] * 3
