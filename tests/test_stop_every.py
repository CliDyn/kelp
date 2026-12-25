"""Tests for ``--stop-every N`` / ``numerics.stop_every`` fixed-length leg stops.

Every test uses synthetic 2-D cases built in ``tmp_path`` and deterministic
fake clocks:

- a leg stops at the first global step ``g > start_step_i`` with ``g % N == 0``
  (start at 0, at a non-multiple restart step, at a multiple, and ``N == 1``);
- two shards with different per-step costs stop at the exact same step;
- an emergency ``--max-wall`` stop before the multiple warns that the leg ended
  off the ``N`` grid and names the realignment step, and the next leg realigns;
- SIGTERM stops immediately (with or without ``--max-wall``);
- a run ending before (or on) the multiple finishes naturally with exit 0, and
  a huge ``N`` (``2**63``) does not overflow;
- cut-and-resumed runs with ``--stop-every`` equal the uncut run bit for bit
  (trajectories and statistics), both single-process and sharded;
- operational invariance (run record, statistics compatibility record, resumed
  cross-run), refusals, ``kelp info --resume``, and zero extra stdout lines
  when ``--stop-every`` is omitted.
"""
from __future__ import annotations

import copy
import dataclasses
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


def _paced_budget(minutes: float, *, step_cost: float):
    """Build a real ``WallBudget`` with a deterministic fake clock that
    advances by ``step_cost`` seconds on each noted step."""
    from kelp.resume import WallBudget

    clock = _FakeClock(0.0)
    budget = WallBudget(minutes, start=0.0, clock=clock)
    real_note_step = budget.note_step

    def _note(_real_seconds: float) -> None:
        clock.t += step_cost
        real_note_step(step_cost)

    budget.note_step = _note  # type: ignore[method-assign]
    return budget, clock


# ---------------------------------------------------------------------------
# 1. Fixed-length stop at the first global step g > start_step_i with g % N == 0
# ---------------------------------------------------------------------------

def test_stop_every_first_multiple_after_start(tmp_path):
    """Each leg stops at the first global step ``g > start_step_i`` with
    ``g % N == 0`` (exit 75), without needing ``--max-wall``:

    - start at 0 -> stops at 6, then 12, then finishes naturally at 15 (exit 0);
    - start at a non-multiple restart step (4, after an off-grid cut at 3) -> stops at 6;
    - start at a multiple (6, after an off-grid cut at 5) -> stops at 12 (not 6);
    - ``N == 1`` from start 0 -> stops at 1, then 3, then finishes at 4.
    """
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET, StopFlag
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    # A. Start at 0 with N=6, n_steps=16 (g = 0..15): stops at 6, 12, finishes at 15.
    dir_a = tmp_path / "start0"
    cfg_a = synth.case_2d_yaml(dir_a, ext=".zarr", n_steps=16, integrator="rk2",
                               temporal_interp=True)
    stops_a: List[int] = []
    for _ in range(5):
        rc = main(["run", str(cfg_a), "--resume", "--stop-every", "6"])
        r = load_restart(str(dir_a / "out_restart.nc"))
        if rc == EXIT_BUDGET:
            stops_a.append(int(r["step_i"]))
        else:
            assert rc == 0 and r["step_i"] == 15 and r["run_complete"] is True
            break
    assert stops_a == [6, 12]

    # B. Start at non-multiple (4) -> stops at 6; start at multiple (6) -> stops at 12.
    for cut_at, expected_next in ((3, 6), (5, 12)):
        sub = tmp_path / f"cut_{cut_at}"
        cfg = synth.case_2d_config(sub, ext=".zarr", n_steps=16, integrator="rk2",
                                   temporal_interp=True, resume="auto",
                                   max_wall_minutes=60.0, stop_every=6)
        # Cut leg 1 off-grid at cut_at via request_stop on a budget.
        from kelp.resume import WallBudget
        b = WallBudget(60.0, start=0.0, clock=_FakeClock(0.0))
        real_note = b.note_step
        seen = {"n": 0}

        def _cut(secs: float, _b=b, _real=real_note, _seen=seen, _target=cut_at) -> None:
            _real(secs)
            if _seen["n"] == _target:
                _b.request_stop()
            _seen["n"] += 1

        b.note_step = _cut  # type: ignore[method-assign]
        recs1 = run_tracking(copy.deepcopy(cfg), budget=b)
        assert recs1[0].stopped_by_budget is True
        assert load_restart(str(sub / "out_restart.nc"))["step_i"] == cut_at

        # Leg 2 starts at cut_at + 1 (4 or 6) with stop_every=6, no budget.
        cfg2 = dataclasses.replace(
            cfg, numerics=dataclasses.replace(cfg.numerics, max_wall_minutes=None)
        )
        recs2 = run_tracking(cfg2, stop_flag=StopFlag())
        assert recs2[0].stopped_by_budget is True
        assert load_restart(str(sub / "out_restart.nc"))["step_i"] == expected_next

    # C. N=1 from start 0, n_steps=5 (g=0..4): stops at 1, then 3, finishes at 4.
    dir_c = tmp_path / "n1"
    cfg_c = synth.case_2d_yaml(dir_c, ext=".zarr", n_steps=5, integrator="rk2",
                               temporal_interp=True)
    stops_c: List[int] = []
    for _ in range(5):
        rc = main(["run", str(cfg_c), "--resume", "--stop-every", "1"])
        r = load_restart(str(dir_c / "out_restart.nc"))
        if rc == EXIT_BUDGET:
            stops_c.append(int(r["step_i"]))
        else:
            assert rc == 0 and r["step_i"] == 4 and r["run_complete"] is True
            break
    assert stops_c == [1, 3]


# ---------------------------------------------------------------------------
# 2. Two shards with very different step costs stop at the exact same step
# ---------------------------------------------------------------------------

def test_two_shards_different_step_costs_stop_together(tmp_path):
    """Two shards running at 6 s/step and 10 s/step under a shared 5-min
    budget drift apart without ``stop_every``, and stop at the exact same
    global step (``6``, then ``12``) with ``stop_every=6``."""
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    # Budget = 5 min (300 s), default ckpt overhead = 100 s -> 200 s usable.
    # At 6 s/step vs 10 s/step, 6 steps cost 36 s and 60 s (both well under 200 s).
    # Without stop_every: shard 0 stops at g=32, shard 1 stops at g=18.
    # With stop_every=6: both stop at g=6 on leg 1 and g=12 on leg 2.
    costs = (6.0, 10.0)

    unaligned: List[int] = []
    for idx, cost in enumerate(costs):
        sdir = tmp_path / f"unaligned_{idx}"
        cfg = synth.case_2d_config(
            sdir, ext=".zarr", n_steps=40, integrator="rk2",
            temporal_interp=True, resume="auto", max_wall_minutes=5.0,
        )
        budget, _ = _paced_budget(5.0, step_cost=cost)
        recs = run_tracking(cfg, budget=budget)
        assert recs[0].stopped_by_budget is True
        unaligned.append(int(load_restart(str(sdir / "out_restart.nc"))["step_i"]))
    assert unaligned[0] != unaligned[1]

    aligned: List[List[int]] = []
    for idx, cost in enumerate(costs):
        sdir = tmp_path / f"aligned_{idx}"
        cfg = synth.case_2d_config(
            sdir, ext=".zarr", n_steps=40, integrator="rk2",
            temporal_interp=True, resume="auto", max_wall_minutes=5.0,
            stop_every=6,
        )
        shard_stops: List[int] = []
        for _ in range(2):
            budget, _ = _paced_budget(5.0, step_cost=cost)
            recs = run_tracking(copy.deepcopy(cfg), budget=budget)
            assert recs[0].stopped_by_budget is True
            shard_stops.append(int(load_restart(str(sdir / "out_restart.nc"))["step_i"]))
        aligned.append(shard_stops)
    assert aligned == [[6, 12], [6, 12]]


# ---------------------------------------------------------------------------
# 3. Emergency --max-wall stop warns off-grid and next leg realigns;
#    WallBudget keeps its 1-step margin (no stop_every look-ahead)
# ---------------------------------------------------------------------------

def test_emergency_budget_stop_warns_and_realigns(tmp_path, capsys):
    """``WallBudget`` keeps its unchanged 1-step margin (refuses a ``stop_every``
    keyword).  When ``--max-wall`` stops a leg before the ``N`` multiple, the
    run prints an off-grid warning naming the realignment step, and the next
    leg stops at that multiple with no warning."""
    from kelp.resume import WallBudget
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    # WallBudget has no stop_every look-ahead arithmetic anymore.
    with pytest.raises(TypeError):
        WallBudget(5.0, stop_every=6)  # type: ignore[call-arg]

    # Budget = 3 min (180 s), default ckpt overhead = 100 s -> 80 s usable.
    # Step cost = 30 s -> 1-step margin = 130 s.
    # g=0: elapsed=30, +130=160 <= 180; g=1: elapsed=60, +130=190 > 180 -> emergency stop at g=1!
    cfg = synth.case_2d_config(
        tmp_path, ext=".zarr", n_steps=16, integrator="rk2",
        temporal_interp=True, resume="auto", max_wall_minutes=3.0,
        stop_every=6,
    )
    capsys.readouterr()
    budget1, _ = _paced_budget(3.0, step_cost=30.0)
    recs1 = run_tracking(copy.deepcopy(cfg), budget=budget1)
    assert recs1[0].stopped_by_budget is True
    assert load_restart(str(tmp_path / "out_restart.nc"))["step_i"] == 1
    out1 = capsys.readouterr().out
    assert "wall budget reached after global step 1" in out1
    assert "off the stop-every 6 grid" in out1
    assert "global step 6" in out1

    # Leg 2 with ample budget starts at g=2 and realigns cleanly at g=6 (no off-grid warning).
    cfg2 = dataclasses.replace(
        cfg, numerics=dataclasses.replace(cfg.numerics, max_wall_minutes=60.0)
    )
    budget2, _ = _paced_budget(60.0, step_cost=1.0)
    recs2 = run_tracking(cfg2, budget=budget2)
    assert recs2[0].stopped_by_budget is True
    assert load_restart(str(tmp_path / "out_restart.nc"))["step_i"] == 6
    out2 = capsys.readouterr().out
    assert "stop-every 6 reached after global step 6" in out2
    assert "off the stop-every" not in out2


# ---------------------------------------------------------------------------
# 4. SIGTERM stops immediately, both with and without --max-wall
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("with_wall", [False, True], ids=["no-wall", "with-wall"])
def test_sigterm_immediate_with_and_without_max_wall(tmp_path, monkeypatch, capsys, with_wall):
    """SIGTERM during step 2 with ``--stop-every 6`` stops immediately after
    global step 2 (not waiting for step 6), exits 75, prints the off-grid
    warning, and restores the previous SIGTERM handler."""
    import kelp.tracking
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from kelp.writers import load_restart

    cfg_path = synth.case_2d_yaml(
        tmp_path, ext=".zarr", n_steps=12, integrator="rk2",
        temporal_interp=True,
    )
    real_step_fn = kelp.tracking.get_integrator
    step_count = {"n": 0}

    def _wrapped_get_integrator(name):
        fn = real_step_fn(name)

        def _step(*a, **kw):
            out = fn(*a, **kw)
            if step_count["n"] == 2:
                os.kill(os.getpid(), signal.SIGTERM)
            step_count["n"] += 1
            return out

        return _step

    monkeypatch.setattr(kelp.tracking, "get_integrator", _wrapped_get_integrator)
    before = signal.getsignal(signal.SIGTERM)
    argv = ["run", str(cfg_path), "--resume", "--stop-every", "6"]
    if with_wall:
        argv += ["--max-wall", "60m"]
    capsys.readouterr()
    rc = main(argv)
    assert signal.getsignal(signal.SIGTERM) is before
    assert rc == EXIT_BUDGET
    r = load_restart(str(tmp_path / "out_restart.nc"))
    assert r["step_i"] == 2 and r["run_complete"] is False
    out = capsys.readouterr().out
    assert "off the stop-every 6 grid" in out


# ---------------------------------------------------------------------------
# 5. Natural end before (or on) the multiple exits 0; huge N does not overflow
# ---------------------------------------------------------------------------

def test_natural_end_before_multiple_exits_0_and_huge_n_no_overflow(tmp_path):
    """A run ending before the multiple (``n_steps=4``, ``stop_every=6``) or
    exactly on the multiple (``n_steps=7``, ``stop_every=6``) finishes
    naturally with exit 0 and marks the restart complete.  A huge ``N``
    (``2**63``) does not overflow."""
    from kelp.cli.main import main
    from kelp.writers import load_restart

    # Ends before multiple (g=0..3, stop_every=6), also with tight-ish 3m wall
    # that fits all 4 steps cleanly.
    for n_steps, tag in ((4, "before"), (7, "on")):
        sub = tmp_path / tag
        cfg = synth.case_2d_yaml(sub, ext=".zarr", n_steps=n_steps,
                                 integrator="rk2", temporal_interp=True)
        assert main(["run", str(cfg), "--resume", "--max-wall", "3m",
                     "--stop-every", "6"]) == 0
        r = load_restart(str(sub / "out_restart.nc"))
        assert r["step_i"] == n_steps - 1 and r["run_complete"] is True

    # Huge N = 2**63 (both with and without --max-wall): no OverflowError.
    huge = str(2**63)
    for extra, tag in (([], "huge_nowall"), (["--max-wall", "60m"], "huge_wall")):
        sub = tmp_path / tag
        cfg = synth.case_2d_yaml(sub, ext=".zarr", n_steps=4,
                                 integrator="rk2", temporal_interp=True)
        assert main(["run", str(cfg), "--resume", "--stop-every", huge, *extra]) == 0
        r = load_restart(str(sub / "out_restart.nc"))
        assert r["step_i"] == 3 and r["run_complete"] is True


# ---------------------------------------------------------------------------
# 6. Cut-and-resumed == uncut bit for bit (trajectories + statistics, sharded)
# ---------------------------------------------------------------------------

@pytest.mark.chain
def test_stop_every_resumed_equals_uncut_and_sharded(tmp_path):
    """Single-process and 2-shard runs cut with ``--stop-every 4`` (including
    one shard recovering from an off-grid emergency budget stop and realigning
    at ``g = 4``) equal the uncut unsharded run bit for bit (trajectories and
    statistics)."""
    utils_dir = str(Path(__file__).resolve().parents[1] / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    import concat_statistics
    import concat_trajectories
    import split_seeds
    from kelp.cli.main import main
    from kelp.core.config import DiffusionConfig, load_config
    from kelp.resume import EXIT_BUDGET
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    n_particles = 12
    n_steps = 15  # final step g = 14 (not a multiple of 4)
    diff = DiffusionConfig(enabled=True, kh_zonal=25.0, kh_meridional=25.0, seed=77)
    stats_sec = _stats_2d()

    ref_dir = tmp_path / "ref"
    ref_cfg = synth.case_2d_yaml(
        ref_dir, ext=".zarr", n_particles=n_particles, n_steps=n_steps,
        integrator="rk2", temporal_interp=True, diffusion=diff,
        statistics=stats_sec,
    )
    rh.uncut(ref_cfg)

    # Single-process multi-leg CLI run with --resume --stop-every 4 (no --max-wall).
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    base_doc = yaml.safe_load(ref_cfg.read_text(encoding="utf-8"))
    sdoc = copy.deepcopy(base_doc)
    sdoc["data"]["output_path"] = str(single_dir / "out.zarr")
    single_yaml = single_dir / "config.yaml"
    single_yaml.write_text(yaml.safe_dump(sdoc, sort_keys=False), encoding="utf-8")

    single_stops: List[int] = []
    for _ in range(6):
        rc = main(["run", str(single_yaml), "--resume", "--stop-every", "4"])
        r = load_restart(str(single_dir / "out_stats_restart.nc"))
        if rc == EXIT_BUDGET:
            single_stops.append(int(r["step_i"]))
        else:
            assert rc == 0 and r["step_i"] == n_steps - 1 and r["run_complete"] is True
            break
    assert single_stops == [4, 8, 12]
    rh.assert_runs_equal(single_dir, ref_dir, label="single-stop-every")

    # 2-shard run: shard 0 takes an off-grid emergency budget stop at g=1 then
    # realigns at g=4 and runs [4, 8, 12]; shard 1 runs cleanly [4, 8, 12].
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    split_seeds.main([str(ref_dir / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards_dir)])
    shard_files = sorted(shards_dir.glob("seeds_shard*.dat"))
    assert len(shard_files) == 2

    shard_trajs: List[Path] = []
    shard_stats: List[Path] = []
    shard_stop_lists: List[List[int]] = []
    for idx, sfile in enumerate(shard_files):
        sdir = tmp_path / f"shard_{idx}"
        sdir.mkdir()
        doc = copy.deepcopy(base_doc)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / f"out_s{idx}.zarr")
        scfg_path = sdir / "config.yaml"
        scfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

        stops: List[int] = []
        if idx == 0:
            # Emergency budget stop at g=1 on leg 1.
            scfg = load_config(str(scfg_path))
            scfg = dataclasses.replace(
                scfg, numerics=dataclasses.replace(
                    scfg.numerics, resume="auto", max_wall_minutes=3.0, stop_every=4
                )
            )
            b_em, _ = _paced_budget(3.0, step_cost=30.0)
            recs = run_tracking(scfg, budget=b_em)
            assert recs[0].stopped_by_budget is True
            stops.append(int(load_restart(str(sdir / f"out_s{idx}_stats_restart.nc"))["step_i"]))

        for _ in range(6):
            rc = main(["run", str(scfg_path), "--resume", "--stop-every", "4"])
            r = load_restart(str(sdir / f"out_s{idx}_stats_restart.nc"))
            if rc == EXIT_BUDGET:
                stops.append(int(r["step_i"]))
            else:
                assert rc == 0 and r["step_i"] == n_steps - 1 and r["run_complete"] is True
                break
        shard_stop_lists.append(stops)
        shard_trajs.append(sdir / f"out_s{idx}.zarr")
        shard_stats.append(sdir / f"out_s{idx}_stats.zarr")

    assert shard_stop_lists == [[1, 4, 8, 12], [4, 8, 12]]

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
# 7. Operational invariance, refusals, kelp info --resume, and stdout parity
# ---------------------------------------------------------------------------

def test_operational_info_log_refusals_and_no_extra_stdout_when_omitted(tmp_path, capsys):
    """``numerics.stop_every`` is operational (excluded from run_record and
    compat_record); omitting it adds no stdout line to budgeted runs; CLI /
    config refusals work; ``kelp info --resume`` reports it with or without
    ``max_wall_minutes``."""
    from kelp.cli.main import main
    from kelp.core.config import NumericsConfig
    from kelp.resume import outputs_section, resume_mode, run_record
    from kelp.statistics.collection import compat_record, resolve_inputs
    from kelp.tracking import run_tracking

    mesh = SimpleNamespace(rotation_angles=None, _gh_cell_size=0.5)
    cfg = synth.case_2d_config(tmp_path / "op", ext=".zarr", n_steps=10,
                               integrator="rk2", temporal_interp=True,
                               statistics=_stats_2d(), resume="auto",
                               max_wall_minutes=30.0)
    with_se = dataclasses.replace(
        cfg, numerics=dataclasses.replace(cfg.numerics, stop_every=4)
    )
    assert resume_mode(NumericsConfig(stop_every=4)) is True

    # Run record and statistics compat_record are invariant to stop_every.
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

    # Cut leg 1 with stop_every=4 (no wall budget), resume leg 2 without stop_every.
    run_tracking(copy.deepcopy(cfg))
    ref_dir = tmp_path / "op_ref"
    rh.move_outputs(tmp_path / "op", ref_dir)
    only_se = dataclasses.replace(
        cfg, numerics=dataclasses.replace(cfg.numerics, max_wall_minutes=None, stop_every=4)
    )
    recs1 = run_tracking(only_se)
    assert recs1[0].stopped_by_budget is True
    recs2 = run_tracking(copy.deepcopy(cfg))
    assert recs2[0].stopped_by_budget is False
    rh.assert_runs_equal(tmp_path / "op", ref_dir, label="cross-stop-every")

    # No extra stdout line when --stop-every is omitted (budgeted run).
    plain_yaml = synth.case_2d_yaml(tmp_path / "plain", ext=".zarr", n_steps=4,
                                    integrator="rk2", temporal_interp=True)
    capsys.readouterr()
    assert main(["run", str(plain_yaml), "--resume", "--max-wall", "60m"]) == 0
    plain_out = capsys.readouterr().out
    assert "resume: wall budget" not in plain_out
    assert "stop every" not in plain_out

    # With --stop-every: startup and stop log print it; checkpoint_freq unchanged.
    se_yaml = synth.case_2d_yaml(tmp_path / "se", ext=".zarr", n_steps=10,
                                 integrator="rk2", temporal_interp=True)
    capsys.readouterr()
    assert main(["run", str(se_yaml), "--resume", "--stop-every", "4"]) == 75
    se_out = capsys.readouterr().out
    assert "resume: stop every 4 steps" in se_out
    assert "resume: stop-every 4 reached after global step 4" in se_out
    assert "too small" not in se_out

    # kelp info --resume prints stop every with or without max_wall_minutes.
    doc = yaml.safe_load(se_yaml.read_text(encoding="utf-8"))
    doc["numerics"]["resume"] = "auto"
    doc["numerics"]["stop_every"] = 4
    se_yaml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["info", str(se_yaml), "--resume"]) == 0
    info_no_wall = buf.getvalue()
    assert "no max wall, stop every 4 steps" in info_no_wall
    assert "state:           resumable" in info_no_wall

    doc["numerics"]["max_wall_minutes"] = 30
    se_yaml.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["info", str(se_yaml), "--resume"]) == 0
    info_with_wall = buf.getvalue()
    assert "max wall 30 min, stop every 4 steps" in info_with_wall
    assert "state:           resumable" in info_with_wall

    # Refusals: CLI non-positive / non-integer -> argparse exit 2;
    # NumericsConfig validation; num_runs > 1 refused in resume mode.
    for bad in ("0", "-1", "-6", "1.5", "abc"):
        with pytest.raises(SystemExit) as exc:
            main(["run", str(plain_yaml), "--resume", "--stop-every", bad])
        assert exc.value.code == 2

    for bad in (0, -2, True, False, 1.5, "6"):
        with pytest.raises(ValueError, match=r"numerics\.stop_every"):
            NumericsConfig(stop_every=bad)  # type: ignore[arg-type]

    multi = synth.case_2d_config(tmp_path / "multi", ext=".zarr", n_steps=4,
                                 stop_every=2)
    multi = dataclasses.replace(
        multi, time=dataclasses.replace(multi.time, num_runs=2, run_interval=1)
    )
    with pytest.raises(ValueError, match=r"time\.num_runs"):
        run_tracking(multi)


# ---------------------------------------------------------------------------
# 8. StopFlag cancels a background reader's shared-cache publisher lock wait
# ---------------------------------------------------------------------------

def test_sigterm_stop_flag_cancels_shared_cache_lock_wait(tmp_path, monkeypatch):
    """Under ``--resume --stop-every 6`` without ``--max-wall``, SIGTERM
    cancels a speculative background read waiting on a sibling's shared-cache
    publisher lock so the checkpoint is written before the lock is released."""
    import fcntl
    import threading
    import kelp.tracking as T
    from kelp.cli.main import main
    from kelp.core.config import load_config
    from kelp.core.shared_fields import SharedFieldCache
    from kelp.readers.fesom2 import Fesom2Reader
    from kelp.resume import EXIT_BUDGET
    from kelp.writers import load_restart

    cfg_path = synth.case_2d_yaml(
        tmp_path, ext=".nc", n_steps=4, integrator="rk2",
        temporal_interp=True,
    )
    doc = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    doc["numerics"]["prefetch_background"] = 1
    doc["numerics"]["shared_fields_dir"] = str(tmp_path / "cache")
    doc["numerics"]["shared_fields_generation"] = "stopflag-sigterm"
    cfg_path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")

    cfg = load_config(str(cfg_path))
    cache = SharedFieldCache(cfg.numerics.shared_fields_dir, T._shared_fields_tag(cfg))
    lock = (cache.root / ".lock").open("a")
    original_get = T._VelCache._shared_get
    original_read = Fesom2Reader.read_velocities
    original_settle = T._VelCache.settle
    speculative = threading.Event()
    reads: List[int] = []
    restart = tmp_path / "out_restart.nc"
    while_locked: List[bool] = []
    signaled = {"done": False}

    def _get(vel_cache, index, *args, **kwargs):
        if index == 2:
            speculative.set()
        result = original_get(vel_cache, index, *args, **kwargs)
        if index == 1:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return result

    def _read(ds, index, *args, **kwargs):
        reads.append(int(index))
        return original_read(ds, index, *args, **kwargs)

    def _check_and_unlock():
        while_locked.append(restart.exists())
        fcntl.flock(lock, fcntl.LOCK_UN)

    release = threading.Timer(3.0, _check_and_unlock)
    settle_dt: List[float] = []

    def _settle(vel_cache):
        import time as _time
        if not signaled["done"]:
            signaled["done"] = True
            assert speculative.wait(2.0)
            release.start()
            t0 = _time.monotonic()
            os.kill(os.getpid(), signal.SIGTERM)
            res = original_settle(vel_cache)
            settle_dt.append(_time.monotonic() - t0)
            return res
        return original_settle(vel_cache)

    monkeypatch.setattr(T._VelCache, "_shared_get", _get)
    monkeypatch.setattr(Fesom2Reader, "read_velocities", staticmethod(_read))
    monkeypatch.setattr(T._VelCache, "settle", _settle)
    before = signal.getsignal(signal.SIGTERM)
    checkpoint_while_locked = False
    try:
        rc = main(["run", str(cfg_path), "--resume", "--stop-every", "6"])
        checkpoint_while_locked = restart.exists() and not while_locked
    finally:
        release.cancel()
        if release.ident is not None:
            release.join()
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()
        cache.close()
    assert signal.getsignal(signal.SIGTERM) is before
    assert rc == EXIT_BUDGET
    assert load_restart(str(restart))["step_i"] == 0
    assert reads == [0, 1]
    assert len(settle_dt) == 1 and settle_dt[0] < 0.5
    assert checkpoint_while_locked is True


# ---------------------------------------------------------------------------
# 9. Scheduled grid hit on the last executable step (forcing exhausted) -> 0
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("temporal_interp,n_time", [
    (False, 7),
    (True, 7),
], ids=["discrete", "temporal_interp"])
def test_grid_hit_on_last_executable_step_exhausted_exits_0(tmp_path, temporal_interp, n_time):
    """When forcing is exhausted right after a scheduled ``--stop-every 6``
    grid hit under ``on_exhausted: stop``, the run completes naturally with
    exit 0 (``run_complete=True``) instead of requesting an empty extra leg."""
    from kelp.cli.main import main
    from kelp.writers import load_restart

    cfg = synth.case_2d_yaml(
        tmp_path, ext=".zarr", n_steps=12, n_time=n_time,
        integrator="euler", temporal_interp=temporal_interp,
    )
    rc = main(["run", str(cfg), "--resume", "--stop-every", "6"])
    assert rc == 0
    r = load_restart(str(tmp_path / "out_restart.nc"))
    assert r["step_i"] == 6
    assert r["run_complete"] is True


# ---------------------------------------------------------------------------
# 10. Resume diagnostics stay byte-identical when stop_every is omitted
# ---------------------------------------------------------------------------

def test_resume_diagnostics_unchanged_without_stop_every(tmp_path):
    """Without ``numerics.stop_every``, resume error diagnostics do not mention
    ``numerics.stop_every``; with it set, they name it."""
    from kelp.cli.main import main
    from kelp.resume import run_destinations
    from kelp.tracking import run_tracking

    # A. run_destinations missing destination
    bare_no = SimpleNamespace(statistics=None, numerics=SimpleNamespace(stop_every=None))
    with pytest.raises(ValueError) as exc_no:
        run_destinations(bare_no, None, trajectories=True)
    assert "stop_every" not in str(exc_no.value)

    bare_yes = SimpleNamespace(statistics=None, numerics=SimpleNamespace(stop_every=6))
    with pytest.raises(ValueError) as exc_yes:
        run_destinations(bare_yes, None, trajectories=True)
    assert "numerics.stop_every" in str(exc_yes.value)

    # B. run_tracking num_runs > 1
    cfg = synth.case_2d_config(tmp_path / "multi", ext=".zarr", n_steps=4, resume="auto")
    cfg = dataclasses.replace(
        cfg, time=dataclasses.replace(cfg.time, num_runs=2, run_interval=1)
    )
    with pytest.raises(ValueError) as exc_rt_no:
        run_tracking(cfg)
    assert "stop_every" not in str(exc_rt_no.value)

    cfg_se = dataclasses.replace(
        cfg, numerics=dataclasses.replace(cfg.numerics, stop_every=6)
    )
    with pytest.raises(ValueError) as exc_rt_yes:
        run_tracking(cfg_se)
    assert "numerics.stop_every" in str(exc_rt_yes.value)

    # C. kelp info --resume num_runs > 1
    ypath = synth.case_2d_yaml(tmp_path / "info", ext=".zarr", n_steps=4)
    doc = yaml.safe_load(ypath.read_text(encoding="utf-8"))
    doc["time"]["num_runs"] = 2
    doc["time"]["run_interval"] = 1
    ypath.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["info", str(ypath), "--resume"]) == 0
    assert "stop_every" not in buf.getvalue()

    doc["numerics"]["stop_every"] = 6
    ypath.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert main(["info", str(ypath), "--resume"]) == 0
    assert "numerics.stop_every" in buf.getvalue()


# ---------------------------------------------------------------------------
# 11. Direct API: stop_flag without run_record / resume mode is refused
# ---------------------------------------------------------------------------

def test_run_single_realization_refuses_stop_flag_without_run_record(tmp_path):
    """Passing ``stop_flag`` to ``run_single_realization`` without
    ``run_record`` (or to ``run_tracking`` outside resume mode) raises
    ``ValueError`` instead of silently returning a partial trajectory."""
    from kelp.readers import get_reader
    from kelp.resume import StopFlag
    from kelp.tracking import run_single_realization, run_tracking

    cfg = synth.case_2d_config(tmp_path, ext=".zarr", n_steps=4,
                               integrator="euler", temporal_interp=True)
    flag = StopFlag()
    flag.request_stop()

    with pytest.raises(ValueError, match=r"stop_flag.*resume mode"):
        run_tracking(cfg, stop_flag=flag)

    reader = get_reader(cfg.mesh.type)
    mesh = reader.load_mesh(cfg.mesh)
    ds = reader.open_dataset(cfg.data.ncinput)
    try:
        from kelp.core.particles import make_state
        import numpy as np
        state = make_state(np.array([4.5]), np.array([4.5]))
        with pytest.raises(ValueError, match=r"stop_flag.*run_record"):
            run_single_realization(
                mesh, ds, reader, state, cfg.mode, cfg.numerics,
                start_time_idx=0, n_steps=4, stop_flag=flag,
            )
    finally:
        ds.close()


# ---------------------------------------------------------------------------
# 12. Emergency / SIGTERM stop landing on a multiple prints no off-grid warning
# ---------------------------------------------------------------------------

def test_emergency_stop_on_grid_multiple_no_off_grid_warning(tmp_path, monkeypatch, capsys):
    """An emergency budget stop or SIGTERM landing on a step ``c`` with
    ``c % N == 0`` (e.g. ``c == 0``) does not print an off-grid warning."""
    import kelp.tracking
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart

    # A. Emergency wall budget stops on global step 0 (0 % 6 == 0).
    sub_a = tmp_path / "em0"
    cfg = synth.case_2d_config(
        sub_a, ext=".zarr", n_steps=10, integrator="rk2",
        temporal_interp=True, resume="auto", max_wall_minutes=3.0,
        stop_every=6,
    )
    capsys.readouterr()
    budget, _ = _paced_budget(3.0, step_cost=100.0)
    recs = run_tracking(cfg, budget=budget)
    assert recs[0].stopped_by_budget is True
    assert load_restart(str(sub_a / "out_restart.nc"))["step_i"] == 0
    out_a = capsys.readouterr().out
    assert "wall budget reached after global step 0" in out_a
    assert "off the stop-every" not in out_a

    # B. SIGTERM (no --max-wall) stops on global step 0 (0 % 6 == 0).
    sub_b = tmp_path / "sig0"
    cfg_path = synth.case_2d_yaml(sub_b, ext=".zarr", n_steps=10,
                                  integrator="rk2", temporal_interp=True)
    real_get = kelp.tracking.get_integrator
    fired = {"yes": False}

    def _wrapped(name):
        fn = real_get(name)

        def _step(*a, **kw):
            out = fn(*a, **kw)
            if not fired["yes"]:
                fired["yes"] = True
                os.kill(os.getpid(), signal.SIGTERM)
            return out

        return _step

    monkeypatch.setattr(kelp.tracking, "get_integrator", _wrapped)
    capsys.readouterr()
    rc = main(["run", str(cfg_path), "--resume", "--stop-every", "6"])
    assert rc == EXIT_BUDGET
    assert load_restart(str(sub_b / "out_restart.nc"))["step_i"] == 0
    out_b = capsys.readouterr().out
    assert "SIGTERM received after global step 0" in out_b
    assert "off the stop-every" not in out_b
