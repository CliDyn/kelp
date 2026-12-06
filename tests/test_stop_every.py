"""Tests for ``--stop-every N`` / ``numerics.stop_every`` wall-budget step alignment.

Every test uses synthetic 2-D cases built in ``tmp_path`` and deterministic
fake clocks:

- ``WallBudget(stop_every=N)`` stops only at global steps ``g`` with
  ``g % N == 0``, at the last multiple whose next ``N`` steps still fit;
- two shards with different per-step costs stop at the same global step;
- a cut-and-resumed run with ``--stop-every`` equals the uncut run bit for bit
  (trajectories and statistics), both single-process and sharded;
- SIGTERM still stops immediately even at a non-multiple of ``N``;
- refusals (``N <= 0``, non-integer, missing wall budget) and operational
  invariance (run record, statistics compatibility record, resumed cross-run);
- ``kelp info --resume`` and the run log report ``stop_every``.
"""
from __future__ import annotations

import copy
import io
import os
import signal
import sys
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import pytest
import yaml

from tests import _resume_helpers as rh
from tests import _stats_synth as synth

GRID = {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}}


def _stats_2d() -> Dict[str, object]:
    return {
        "grids": GRID,
        "end_record": True,
        "items": [
            {"name": "presence", "type": "counts", "by": ["cell"], "grid": "g"},
            {"name": "vel", "type": "sums", "by": ["cell"], "grid": "g",
             "quantities": ["u", "v"]},
            {"name": "sec", "type": "crossings", "by": ["line", "direction"],
             "per_particle": True, "log": True,
             "lines": {"inline": [
                 {"name": "m3515", "coords": [[3.515, 3.2], [3.515, 6.8]]},
             ]}},
        ],
    }


class _FakeClock:
    def __init__(self, t: float = 0.0) -> None:
        self.t = float(t)

    def __call__(self) -> float:
        return self.t


def _paced_budget(minutes: float, *, stop_every: int, step_cost: float):
    """Build a real ``WallBudget`` with a deterministic fake clock that
    advances by ``step_cost`` seconds on each noted step."""
    from kelp.resume import WallBudget

    clock = _FakeClock(0.0)
    budget = WallBudget(minutes, start=0.0, clock=clock, stop_every=stop_every)
    real_note_step = budget.note_step

    def _note(_real_seconds: float) -> None:
        clock.t += step_cost
        real_note_step(step_cost)

    budget.note_step = _note  # type: ignore[method-assign]
    return budget, clock


# ---------------------------------------------------------------------------
# 1. WallBudget: multiple of N, last fitting multiple, sliding-window margin
# ---------------------------------------------------------------------------

def test_wall_budget_stop_every_last_fitting_multiple():
    """With ``stop_every=N`` the budget stops only at ``g % N == 0``, at the
    last multiple that still fits when the margin covers the ``N`` steps up to
    the next multiple."""
    from kelp.resume import WallBudget

    clock = _FakeClock(0.0)
    # budget = 300 s, ckpt = 4 s -> fixed overhead = 1.5*4 + 10 = 16 s.
    # Each step takes 20 s; next 6 steps take 120 s -> margin = 136 s.
    # Usable time before checkpoint = 284 s.
    # Multiples of 6:
    #   g =  0: elapsed =  20, +136 = 156 <= 300 -> continue
    #   g =  6: elapsed = 140, +136 = 276 <= 300 -> continue (g = 12 fits: 260 + 16 = 276)
    #   g = 12: elapsed = 260, +136 = 396 >  300 -> STOP (g = 18 would be 380 + 16 = 396)
    b = WallBudget(5.0, start=0.0, clock=clock, stop_every=6)
    assert b.stop_every == 6
    b.note_checkpoint(4.0)

    stopped = None
    for g in range(25):
        clock.t += 20.0
        b.note_step(20.0)
        if b.should_stop(g):
            stopped = g
            break
    assert stopped == 12
    assert stopped % 6 == 0
    assert b.stopped_at == 12

    # Exact boundary test at a multiple vs non-multiple:
    # elapsed + margin == budget_s -> False; + 1e-6 -> False at non-multiple, True at multiple.
    c2 = _FakeClock(0.0)
    b2 = WallBudget(5.0, start=0.0, clock=c2, stop_every=6)
    b2.note_checkpoint(4.0)
    b2.note_step(20.0)
    assert b2.margin() == pytest.approx(6 * 20.0 + 1.5 * 4.0 + 10.0)
    c2.t = 300.0 - b2.margin()
    assert not b2.should_stop(6)
    c2.t += 1e-6
    for non_mult in (1, 2, 3, 4, 5, 7, 11):
        assert not b2.should_stop(non_mult)
    assert b2.stopped_at is None
    assert b2.should_stop(6)
    assert b2.stopped_at == 6

    # Spiky steps (1 slow read step + 5 fast steps): sliding-window margin is
    # 50 + 5*2 = 60 s (not 6*50 = 300 s), and drops to 12 s once the spike ages out.
    c3 = _FakeClock(0.0)
    b3 = WallBudget(10.0, start=0.0, clock=c3, stop_every=6)
    b3.note_checkpoint(4.0)
    b3.note_step(50.0)
    for _ in range(5):
        b3.note_step(2.0)
    assert b3.margin() == pytest.approx(60.0 + 16.0)
    for _ in range(25):
        b3.note_step(2.0)
    assert b3.margin() == pytest.approx(12.0 + 16.0)

    # stop_every=1 matches stop_every=None.
    c4 = _FakeClock(0.0)
    b_none = WallBudget(5.0, start=0.0, clock=c4)
    b_one = WallBudget(5.0, start=0.0, clock=c4, stop_every=1)
    assert b_none.stop_every == 1 and b_one.stop_every == 1
    for s in (1.0, 5.0, 2.0):
        b_none.note_step(s)
        b_one.note_step(s)
    assert b_one.margin() == b_none.margin()

    # Refusals on WallBudget.
    for bad in (0, -1, -6, True, False, 1.5, "6"):
        with pytest.raises(ValueError, match="stop_every"):
            WallBudget(5.0, stop_every=bad)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. SIGTERM stays immediate even at a non-multiple of N
# ---------------------------------------------------------------------------

def test_stop_every_sigterm_immediate(tmp_path):
    """SIGTERM (``request_stop``) stops at the next step boundary immediately
    without waiting for a multiple of ``N`` — both on ``WallBudget`` directly
    and inside ``run_tracking``."""
    from kelp.resume import WallBudget, install_sigterm
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    before = signal.getsignal(signal.SIGTERM)
    b = WallBudget(60.0, stop_every=6)
    restore = install_sigterm(b)
    try:
        assert not b.should_stop(1)
        assert not b.should_stop(6)
        os.kill(os.getpid(), signal.SIGTERM)
        assert b.should_stop(1)
        assert b.stopped_at == 1
    finally:
        restore()
    assert signal.getsignal(signal.SIGTERM) is before

    # End-to-end inside run_tracking: request_stop during step 2 with stop_every=6
    # stops right after global step 2 (not step 6).
    cfg = synth.case_2d_config(
        tmp_path, ext=".zarr", n_steps=12, integrator="rk2",
        temporal_interp=True, resume="auto", max_wall_minutes=60.0,
        stop_every=6,
    )
    clock = _FakeClock(0.0)
    budget = WallBudget(60.0, start=0.0, clock=clock, stop_every=6)
    real_note = budget.note_step
    seen_steps = {"n": 0}

    def _note_and_term(secs: float) -> None:
        real_note(secs)
        if seen_steps["n"] == 2:
            budget.request_stop()
        seen_steps["n"] += 1

    budget.note_step = _note_and_term  # type: ignore[method-assign]
    recs = run_tracking(copy.deepcopy(cfg), budget=budget)
    assert len(recs) == 1 and recs[0].stopped_by_budget is True
    restart = load_restart(str(tmp_path / "out_restart.nc"))
    assert restart["step_i"] == 2
    assert restart["run_complete"] is False


# ---------------------------------------------------------------------------
# 3. Two shards with different step costs stop at the same global step
# ---------------------------------------------------------------------------

def test_two_shards_different_step_costs_stop_together(tmp_path):
    """Two shards running at different speeds drift apart without
    ``stop_every``, and stop at the exact same global step with
    ``stop_every=6``."""
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    # Budget = 5 min (300 s), default ckpt overhead = 1.5*60 + 10 = 100 s.
    # Shard A: 8.5 s/step; Shard B: 9.5 s/step.
    # Without stop_every (N=1): A stops at g=22, B stops at g=20 (drift!).
    # With stop_every=6:
    #   A: g=12 -> 110.5 + 51 + 100 = 261.5 <= 300; g=18 -> 161.5 + 51 + 100 = 312.5 > 300 -> 18
    #   B: g=12 -> 123.5 + 57 + 100 = 280.5 <= 300; g=18 -> 180.5 + 57 + 100 = 337.5 > 300 -> 18
    # Both stop at g=18.
    costs = (8.5, 9.5)

    unaligned_stops: List[int] = []
    for idx, cost in enumerate(costs):
        sdir = tmp_path / f"unaligned_{idx}"
        cfg = synth.case_2d_config(
            sdir, ext=".zarr", n_steps=24, integrator="rk2",
            temporal_interp=True, resume="auto", max_wall_minutes=5.0,
        )
        budget, _ = _paced_budget(5.0, stop_every=1, step_cost=cost)
        recs = run_tracking(cfg, budget=budget)
        assert recs[0].stopped_by_budget is True
        unaligned_stops.append(int(load_restart(str(sdir / "out_restart.nc"))["step_i"]))
    assert unaligned_stops == [22, 20]
    assert unaligned_stops[0] != unaligned_stops[1]

    aligned_stops: List[int] = []
    for idx, cost in enumerate(costs):
        sdir = tmp_path / f"aligned_{idx}"
        cfg = synth.case_2d_config(
            sdir, ext=".zarr", n_steps=24, integrator="rk2",
            temporal_interp=True, resume="auto", max_wall_minutes=5.0,
            stop_every=6,
        )
        budget, _ = _paced_budget(5.0, stop_every=6, step_cost=cost)
        recs = run_tracking(cfg, budget=budget)
        assert recs[0].stopped_by_budget is True
        step_i = int(load_restart(str(sdir / "out_restart.nc"))["step_i"])
        assert step_i % 6 == 0
        aligned_stops.append(step_i)
    assert aligned_stops == [18, 18]


# ---------------------------------------------------------------------------
# 4. Cut-and-resumed run with stop_every equals uncut run bit for bit
#    (trajectories + statistics, single-process and sharded)
# ---------------------------------------------------------------------------

def test_stop_every_resumed_equals_uncut_and_sharded(tmp_path):
    """Single-process and 2-shard runs cut on a fake-clock budget with
    ``stop_every=4`` stop only at multiples of 4, finish naturally at a
    non-multiple final step, and equal the uncut unsharded run bit for bit
    (trajectories and statistics)."""
    utils_dir = str(Path(__file__).resolve().parents[1] / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    import concat_statistics
    import concat_trajectories
    import split_seeds
    from kelp.core.config import DiffusionConfig, load_config
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    n_particles = 12
    n_steps = 15  # final step is g = 14 (not a multiple of 4)
    diff = DiffusionConfig(enabled=True, kh_zonal=25.0, kh_meridional=25.0, seed=77)
    stats_sec = _stats_2d()

    ref_dir = tmp_path / "ref"
    ref_cfg = synth.case_2d_yaml(
        ref_dir, ext=".zarr", n_particles=n_particles, n_steps=n_steps,
        integrator="rk2", temporal_interp=True, diffusion=diff,
        statistics=stats_sec,
    )
    rh.uncut(ref_cfg)

    # Single-process multi-leg run with stop_every=4:
    # Budget = 3 min (180 s), default ckpt overhead = 100 s -> 80 s usable.
    # Step cost = 10 s -> 4-step margin = 40 s.
    # Leg 1: g=0 (10+40+100=150<=180), g=4 (50+40+100=190>180) -> stops at g=4.
    # Leg 2: g=5..8 -> g=8 (40+40+100=180<=180), g=12 (80+40+100=220>180) -> stops at g=12.
    # Leg 3: g=13..14 -> completes naturally at g=14.
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    base_doc = yaml.safe_load(ref_cfg.read_text(encoding="utf-8"))
    sdoc = copy.deepcopy(base_doc)
    sdoc["data"]["output_path"] = str(single_dir / "out.zarr")
    sdoc["numerics"]["resume"] = "auto"
    sdoc["numerics"]["max_wall_minutes"] = 3.0
    sdoc["numerics"]["stop_every"] = 4
    single_yaml = single_dir / "config.yaml"
    single_yaml.write_text(yaml.safe_dump(sdoc, sort_keys=False), encoding="utf-8")

    single_stops: List[int] = []
    for _ in range(6):
        cfg = load_config(str(single_yaml))
        budget, _ = _paced_budget(3.0, stop_every=4, step_cost=10.0)
        recs = run_tracking(cfg, budget=budget)
        assert len(recs) == 1
        r = load_restart(str(single_dir / "out_stats_restart.nc"))
        if recs[0].stopped_by_budget:
            assert r["step_i"] % 4 == 0
            single_stops.append(int(r["step_i"]))
        else:
            assert r["step_i"] == n_steps - 1
            assert r["run_complete"] is True
            break
    assert single_stops == [4, 12]
    rh.assert_runs_equal(single_dir, ref_dir, label="single-stop-every")

    # Sharded (2 shards with different step costs 10.0 s vs 11.0 s):
    # Check both shards stop at the SAME global steps [4, 12] (Wait: at cost=11.0,
    # leg 2 at g=8 has elapsed=44, +44+100=188>180 -> stops at 8; use 9.5 vs 10.5
    # with budget 3.1 min = 186 s:
    #   cost 9.5: leg1 g=0(147.5), g=4(185.5<=186)... use cost 10.0 vs 10.5, budget 3.0m=180s:
    #   At cost 10.5: leg1 g=0 (10.5+42+100=152.5<=180), g=4 (52.5+42+100=194.5>180) -> 4;
    #   leg2 g=5..8 (42+42+100=184>180) -> 8.
    #   Use cost 9.0 vs 9.5 with budget 3.0m = 180s:
    #     cost 9.0: leg1 g=0(145<=180), g=4(181>180) -> 4;
    #               leg2 g=8(172<=180), g=12(208>180) -> 12;
    #               leg3 g=13..14 -> complete.
    #     cost 9.5: leg1 g=0(147.5<=180), g=4(185.5>180) -> 4;
    #               leg2 g=8(176<=180), g=12(214>180) -> 12;
    #               leg3 g=13..14 -> complete.
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    split_seeds.main([str(ref_dir / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards_dir)])
    shard_files = sorted(shards_dir.glob("seeds_shard*.dat"))
    assert len(shard_files) == 2

    shard_trajs: List[Path] = []
    shard_stats: List[Path] = []
    shard_stop_lists: List[List[int]] = []
    for idx, (sfile, cost) in enumerate(zip(shard_files, (9.0, 9.5))):
        sdir = tmp_path / f"shard_{idx}"
        sdir.mkdir()
        doc = copy.deepcopy(base_doc)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / f"out_s{idx}.zarr")
        doc["numerics"]["resume"] = "auto"
        doc["numerics"]["max_wall_minutes"] = 3.0
        doc["numerics"]["stop_every"] = 4
        scfg_path = sdir / "config.yaml"
        scfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

        stops: List[int] = []
        for _ in range(6):
            scfg = load_config(str(scfg_path))
            budget, _ = _paced_budget(3.0, stop_every=4, step_cost=cost)
            recs = run_tracking(scfg, budget=budget)
            r = load_restart(str(sdir / f"out_s{idx}_stats_restart.nc"))
            if recs[0].stopped_by_budget:
                assert r["step_i"] % 4 == 0
                stops.append(int(r["step_i"]))
            else:
                assert r["step_i"] == n_steps - 1
                assert r["run_complete"] is True
                break
        shard_stop_lists.append(stops)
        shard_trajs.append(sdir / f"out_s{idx}.zarr")
        shard_stats.append(sdir / f"out_s{idx}_stats.zarr")

    assert shard_stop_lists == [[4, 12], [4, 12]]

    merged_traj = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged_traj), *(str(p) for p in shard_trajs)])
    rh.assert_stores_bitwise(
        merged_traj, ref_dir / "out.zarr",
        skip_attrs=("kelp_run_record", "sharded_from"),
        label="sharded-stop-every-traj",
    )

    merged_stats = tmp_path / "merged_stats.zarr"
    rc = concat_statistics.main([
        "--kind", "shards", "--expected-particles", str(n_particles),
        str(merged_stats), *(str(p) for p in shard_stats),
    ])
    assert rc == 0
    rh.assert_content_equal(merged_stats, ref_dir / "out_stats.zarr",
                            label="sharded-stop-every-stats")


# ---------------------------------------------------------------------------
# 5. Operational, not run-defining (run_record, compat_record, cross-resume)
# ---------------------------------------------------------------------------

def test_stop_every_operational_not_run_defining(tmp_path):
    """``numerics.stop_every`` is excluded from the run record and statistics
    compatibility record; a run cut with ``stop_every`` can be resumed without
    it (or with another value) and still equals the uncut run bit for bit."""
    import dataclasses
    from kelp.resume import outputs_section, run_record
    from kelp.statistics.collection import compat_record, resolve_inputs
    from kelp.tracking import run_tracking

    mesh = SimpleNamespace(rotation_angles=None, _gh_cell_size=0.5)
    cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=10,
                               integrator="rk2", temporal_interp=True,
                               statistics=_stats_2d(), resume="auto",
                               max_wall_minutes=3.0)
    with_se = dataclasses.replace(
        cfg, numerics=dataclasses.replace(cfg.numerics, stop_every=4)
    )

    out = outputs_section(cfg, output_path=cfg.data.output_path,
                          particle_offset=0, temporal_interp=True)
    r0 = run_record(cfg, mesh, temporal_interp=True, composition=None,
                    time_averaging="instant", selection={"n_particles": 6},
                    outputs=out)
    r1 = run_record(with_se, mesh, temporal_interp=True, composition=None,
                    time_averaging="instant", selection={"n_particles": 6},
                    outputs=out)
    assert r0 == r1

    inputs = resolve_inputs(cfg.statistics)
    c0 = compat_record(cfg, mesh, temporal_interp=True, composition=None,
                       time_averaging="instant", inputs=inputs)
    c1 = compat_record(with_se, mesh, temporal_interp=True, composition=None,
                       time_averaging="instant", inputs=inputs)
    assert c0 == c1

    # Cut leg 1 with stop_every=4, then resume leg 2 without stop_every -> accepted
    # and bit-identical to the uncut run.
    run_tracking(copy.deepcopy(cfg))
    ref_dir = tmp_path / "ref"
    rh.move_outputs(tmp_path, ref_dir)

    b1, _ = _paced_budget(3.0, stop_every=4, step_cost=10.0)
    recs1 = run_tracking(copy.deepcopy(with_se), budget=b1)
    assert recs1[0].stopped_by_budget is True
    # Resume with stop_every=None (no refusal, finishes cleanly).
    recs2 = run_tracking(copy.deepcopy(cfg))
    assert recs2[0].stopped_by_budget is False
    rh.assert_runs_equal(tmp_path, ref_dir, label="cross-stop-every-resume")


# ---------------------------------------------------------------------------
# 6. CLI flags, refusals, kelp info --resume, and run log
# ---------------------------------------------------------------------------

def test_cli_stop_every_flags_and_refusals(tmp_path, monkeypatch):
    """CLI ``--stop-every`` reaches ``NumericsConfig`` and ``WallBudget``;
    non-positive / non-integer values exit 2 via argparse; using
    ``--stop-every`` or ``numerics.stop_every`` without a wall budget is
    refused; ``--max-wall`` alone (without ``--resume``) is accepted."""
    import kelp.tracking
    from kelp.cli.main import main
    from kelp.core.config import NumericsConfig
    from kelp.resume import EXIT_BUDGET, WallBudget

    cfg_path = synth.case_2d_yaml(tmp_path, ext=".zarr", n_steps=10)
    calls = []

    def _capture(config, **kw):
        calls.append((config, kw))
        return [SimpleNamespace(stopped_by_budget=True)]

    monkeypatch.setattr(kelp.tracking, "run_tracking", _capture)

    # --resume --max-wall --stop-every (checkpoint_freq is unchanged)
    assert main(["run", str(cfg_path), "--resume", "--max-wall", "30m",
                 "--stop-every", "6"]) == EXIT_BUDGET
    config, kw = calls[-1]
    assert config.numerics.stop_every == 6
    assert config.numerics.checkpoint_freq == 0
    assert isinstance(kw["budget"], WallBudget)
    assert kw["budget"].stop_every == 6

    # --max-wall alone (no --resume) + --stop-every works
    assert main(["run", str(cfg_path), "--max-wall", "30m",
                 "--stop-every", "4", "--checkpoint-freq", "5"]) == EXIT_BUDGET
    config, kw = calls[-1]
    assert config.numerics.resume == "never"
    assert config.numerics.stop_every == 4
    assert kw["checkpoint_freq"] == 5
    assert kw["budget"].stop_every == 4

    # Bad values -> argparse exit 2 before run_tracking
    for bad in ("0", "-1", "-6", "1.5", "abc"):
        n = len(calls)
        with pytest.raises(SystemExit) as exc:
            main(["run", str(cfg_path), "--resume", "--max-wall", "30m",
                  "--stop-every", bad])
        assert exc.value.code == 2
        assert len(calls) == n

    # Missing wall budget -> refused before run_tracking
    for argv in (
        ["run", str(cfg_path), "--stop-every", "6"],
        ["run", str(cfg_path), "--resume", "--stop-every", "6"],
    ):
        n = len(calls)
        with pytest.raises(ValueError, match=r"stop_every.*max_wall|wall budget"):
            main(argv)
        assert len(calls) == n

    # YAML stop_every + CLI --max-wall works; YAML stop_every alone refused
    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    doc["numerics"]["stop_every"] = 6
    cfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    assert main(["run", str(cfg_path), "--max-wall", "20m"]) == EXIT_BUDGET
    assert calls[-1][1]["budget"].stop_every == 6
    with pytest.raises(ValueError, match=r"stop_every.*max_wall|wall budget"):
        main(["run", str(cfg_path), "--resume"])

    # YAML max_wall_minutes + CLI --stop-every works
    doc["numerics"].pop("stop_every")
    doc["numerics"]["max_wall_minutes"] = 20
    cfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    assert main(["run", str(cfg_path), "--stop-every", "8"]) == EXIT_BUDGET
    assert calls[-1][1]["budget"].stop_every == 8

    # NumericsConfig validation
    for bad in (0, -2, True, False, 1.5, "6"):
        with pytest.raises(ValueError, match=r"numerics\.stop_every"):
            NumericsConfig(stop_every=bad)  # type: ignore[arg-type]

    # Direct run_tracking refusal when stop_every is set without a wall budget
    monkeypatch.undo()
    bare = synth.case_2d_config(tmp_path / "direct", ext=".zarr", n_steps=4,
                                resume="auto", stop_every=4)
    with pytest.raises(ValueError, match=r"stop_every.*max_wall|wall budget"):
        kelp.tracking.run_tracking(bare)


def test_info_and_run_log_print_stop_every(tmp_path, capsys):
    """``kelp info --resume`` and the run log print ``stop_every`` alongside
    the wall budget."""
    from kelp.cli.main import main
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking

    cfg_path = synth.case_2d_yaml(
        tmp_path, ext=".zarr", n_steps=10, integrator="rk2",
        temporal_interp=True,
    )
    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    doc["numerics"]["resume"] = "auto"
    doc["numerics"]["max_wall_minutes"] = 3.0
    doc["numerics"]["stop_every"] = 4
    cfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["info", str(cfg_path), "--resume"]) == 0
    info_out = buf.getvalue()
    assert "Resume:" in info_out
    assert "max wall 3 min, stop every 4 steps" in info_out

    # Without max_wall_minutes: info reports not resumable
    doc_bad = copy.deepcopy(doc)
    doc_bad["numerics"].pop("max_wall_minutes")
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(doc_bad, sort_keys=False), encoding="utf-8")
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["info", str(bad_path), "--resume"]) == 0
    bad_out = buf.getvalue()
    assert "stop every 4 steps" in bad_out
    assert "not resumable:" in bad_out and "wall budget" in bad_out

    # Run log prints stop_every at startup and on the wall-budget stop line
    capsys.readouterr()
    cfg = load_config(str(cfg_path))
    budget, _ = _paced_budget(3.0, stop_every=4, step_cost=10.0)
    recs = run_tracking(cfg, budget=budget)
    assert recs[0].stopped_by_budget is True
    run_out = capsys.readouterr().out
    assert "resume: wall budget 3 min, stop every 4 steps" in run_out
    stop_lines = [ln for ln in run_out.splitlines() if "wall budget reached" in ln]
    assert len(stop_lines) == 1
    assert "after global step 4" in stop_lines[0]
    assert "stop every 4" in stop_lines[0]
