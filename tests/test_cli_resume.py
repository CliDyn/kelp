"""The resume options of the ``kelp`` command line.

``kelp run --resume`` / ``--max-wall`` (the configuration they reach, the wall
budget and its clock, exit status 0 / 75, SIGTERM as a stop request) and the
``Resume:`` block of ``kelp info`` (restart file, last checkpoint, record
counts, statistics generation, state).

``run_tracking`` is replaced by a stand-in in the ``kelp run`` tests; the
``kelp info`` tests read real files written in ``tmp_path``: the synthetic 2-D
case (``tests._stats_synth.case_2d_yaml``), a trajectory store written by
``TrajectoryWriter``, a restart written by ``write_restart_file`` and a
statistics store created by ``StatisticsStore``.
"""
from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from kelp.cli.main import main
from tests import _stats_synth as synth

GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}
COUNTS = {"grids": GRID, "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
N_PARTICLES = 6


def _yaml(tmp_path, *, numerics=None, time_=None, **kw) -> Path:
    """The 2-D case as a YAML file, with extra ``numerics`` / ``time`` keys."""
    path = synth.case_2d_yaml(tmp_path, n_particles=N_PARTICLES, **kw)
    doc = yaml.safe_load(path.read_text())
    doc["numerics"].update(numerics or {})
    doc["time"].update(time_ or {})
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _edit(path: Path, section: str, **values) -> None:
    doc = yaml.safe_load(path.read_text())
    doc[section].update(values)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


class _Capture:
    """A stand-in for ``kelp.tracking.run_tracking``: records its arguments
    and returns ``records``; ``inside`` runs within the call."""

    def __init__(self, records=(), inside=None):
        self.records = list(records)
        self.inside = inside
        self.calls = []

    def __call__(self, config, **kw):
        self.calls.append((config, kw))
        if self.inside is not None:
            self.inside(config, kw)
        return list(self.records)


# ---------------------------------------------------------------------------
# kelp run
# ---------------------------------------------------------------------------

def test_run_flags_reach_config(tmp_path, monkeypatch):
    """``--resume`` sets ``numerics.resume: auto``, ``--max-wall`` the budget
    in minutes and a ``WallBudget`` handed to ``run_tracking``; a record that
    stopped on the budget gives exit status 75, else 0; a malformed
    ``--max-wall`` exits 2 through argparse.

    Red on a source without the options: argparse exits 2 with
    ``unrecognized arguments: --resume``."""
    import kelp.tracking
    from kelp.resume import EXIT_BUDGET, WallBudget

    cfg = str(_yaml(tmp_path))
    fake = _Capture(records=[SimpleNamespace(stopped_by_budget=False)])
    monkeypatch.setattr(kelp.tracking, "run_tracking", fake)
    assert main(["run", cfg, "--resume", "--max-wall", "1.5h"]) == 0
    config, kw = fake.calls[-1]
    assert config.numerics.resume == "auto"
    assert config.numerics.max_wall_minutes == 90.0
    assert isinstance(kw["budget"], WallBudget)
    assert kw["budget"].budget_s == 5400.0

    fake.records = [SimpleNamespace(stopped_by_budget=False),
                    SimpleNamespace(stopped_by_budget=True)]
    assert main(["run", cfg, "--resume", "--max-wall", "55m"]) == EXIT_BUDGET == 75
    assert fake.calls[-1][1]["budget"].budget_s == 55 * 60.0

    fake.records = []                       # a complete run: nothing to do
    assert main(["run", cfg, "--resume"]) == 0
    config, kw = fake.calls[-1]
    assert config.numerics.resume == "auto"
    assert config.numerics.max_wall_minutes is None
    assert kw.get("budget") is None         # no budget without a wall

    for bad in ("5s", "0", "-3m", "soon"):
        n = len(fake.calls)
        with pytest.raises(SystemExit) as exc:
            main(["run", cfg, "--max-wall", bad])
        assert exc.value.code == 2
        assert len(fake.calls) == n         # refused before the run


def test_run_without_flags_unchanged(tmp_path, monkeypatch):
    """Without the options and the keys ``run_tracking`` gets no budget and
    the configuration keeps ``resume: never``; the exit status is 0.  A
    configured ``numerics.max_wall_minutes`` alone gives a budget.

    Red on a source without the budget: the configured wall produces no
    ``budget`` keyword (``KeyError: 'budget'``)."""
    import kelp.tracking

    cfg = _yaml(tmp_path)
    fake = _Capture(records=[SimpleNamespace(stopped_by_budget=False)])
    monkeypatch.setattr(kelp.tracking, "run_tracking", fake)
    assert main(["run", str(cfg)]) == 0
    config, kw = fake.calls[-1]
    assert config.numerics.resume == "never"
    assert config.numerics.max_wall_minutes is None
    assert kw.get("budget") is None

    _edit(cfg, "numerics", max_wall_minutes=20)
    assert main(["run", str(cfg)]) == 0
    config, kw = fake.calls[-1]
    assert config.numerics.resume == "never"
    assert kw["budget"].budget_s == 1200.0


def test_budget_clock_starts_before_the_config(tmp_path, monkeypatch):
    """The budget counts from the start of ``kelp run``: its start lies
    before ``load_config`` (and the import of the tracking loop) ran.

    Mutant: ``WallBudget(minutes)`` without ``start=`` (the clock starts
    when the budget is built, after the config was read) -> the start is
    later than the instant ``load_config`` was entered."""
    import kelp.core.config
    import kelp.tracking

    seen = {}
    real = kelp.core.config.load_config

    def _load(path):
        seen["t_load"] = time.monotonic()
        time.sleep(0.05)
        return real(path)

    monkeypatch.setattr(kelp.core.config, "load_config", _load)
    fake = _Capture(records=[SimpleNamespace(stopped_by_budget=False)])
    monkeypatch.setattr(kelp.tracking, "run_tracking", fake)
    assert main(["run", str(_yaml(tmp_path)), "--max-wall", "10m"]) == 0
    budget = fake.calls[-1][1]["budget"]
    assert budget._start <= seen["t_load"]
    assert budget.elapsed() >= 0.05


def test_sigterm_requests_stop(tmp_path, monkeypatch):
    """With a budget, SIGTERM during the run asks the budget to stop at the
    next step boundary; after ``main`` returns the previous handler is back.

    Mutant: no ``install_sigterm`` -> the test's own handler receives the
    signal and ``should_stop(0)`` stays False; no ``restore()`` -> the
    handler after the call is not the previous one."""
    import kelp.tracking

    hits = []

    def _previous(signum, frame):
        hits.append(signum)

    seen = {}

    def _inside(config, kw):
        budget = kw["budget"]
        seen["before"] = budget.should_stop(0)
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.01)
        seen["after"] = budget.should_stop(0)

    old = signal.signal(signal.SIGTERM, _previous)
    try:
        fake = _Capture(records=[SimpleNamespace(stopped_by_budget=True)], inside=_inside)
        monkeypatch.setattr(kelp.tracking, "run_tracking", fake)
        rc = main(["run", str(_yaml(tmp_path)), "--resume", "--max-wall", "600m"])
        assert signal.getsignal(signal.SIGTERM) is _previous
    finally:
        signal.signal(signal.SIGTERM, old)
    assert rc == 75
    assert seen == {"before": False, "after": True}
    assert hits == []


def test_sigterm_handler_restored_after_an_error(tmp_path, monkeypatch):
    """A run that raises still restores the previous SIGTERM handler.

    Mutant: ``restore()`` outside a ``finally`` -> the handler of the budget
    stays installed after the exception."""
    import kelp.tracking

    def _boom(config, kw):
        raise ValueError("refused")

    marker = signal.getsignal(signal.SIGTERM)
    fake = _Capture(inside=_boom)
    monkeypatch.setattr(kelp.tracking, "run_tracking", fake)
    with pytest.raises(ValueError, match="refused"):
        main(["run", str(_yaml(tmp_path)), "--max-wall", "5m"])
    assert signal.getsignal(signal.SIGTERM) is marker


# ---------------------------------------------------------------------------
# kelp info
# ---------------------------------------------------------------------------

def _info(cfg, *extra) -> str:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main(["info", str(cfg), *extra])
    assert rc == 0
    return buf.getvalue()


def _record(cfg_path, *, n_particles=N_PARTICLES) -> str:
    """The run record a run of ``cfg_path`` writes, without its mesh."""
    from kelp.core.config import load_config
    from kelp.resume import outputs_section, run_record

    cfg = load_config(str(cfg_path))
    outputs = outputs_section(cfg, output_path=cfg.data.output_path, particle_offset=0,
                              temporal_interp=bool(cfg.numerics.temporal_interp))
    return run_record(cfg, None, selection={"n_particles": n_particles}, outputs=outputs)


def _store(path, n_records, record):
    """A trajectory store of ``n_records`` records carrying ``record``."""
    from kelp.core.particles import make_state
    from kelp.writers import TrajectoryWriter

    w = TrajectoryWriter(str(path), N_PARTICLES, metadata={"kelp_run_record": record})
    w.open()
    st = make_state(np.linspace(4.0, 5.0, N_PARTICLES), np.linspace(4.0, 5.0, N_PARTICLES))
    for k in range(n_records):
        w.append(st, float(k + 1) * 3600.0)
    w.close()
    return str(path)


def _restart(path, *, step_i, n_records, record, statistics=None):
    """A resume-mode restart written by ``write_restart_file``."""
    import netCDF4
    from kelp.core.particles import make_state
    from kelp.writers import write_restart_file

    st = make_state(np.linspace(4.0, 5.0, N_PARTICLES), np.linspace(4.0, 5.0, N_PARTICLES))
    write_restart_file(str(path), st, step_i, step_i + 1, run_record=record,
                       n_records=n_records, sim_time=(step_i + 1) * 3600.0, t_g0=0.0)
    if statistics is not None:
        with netCDF4.Dataset(str(path), "a") as ds:
            ds.setncattr("restart_statistics", json.dumps(statistics))
    return str(path)


RESUME_KEYS = {"resume": "auto", "max_wall_minutes": 55}


def _block(text: str) -> list:
    lines = text.splitlines()
    i = next(k for k, line in enumerate(lines) if line.startswith("  Resume:"))
    return lines[i:]


def test_info_resume_block(tmp_path):
    """The ``Resume:`` block, printed last: restart file, last checkpoint
    with the steps done and left, the records at the checkpoint against the
    records the store holds, and the state.

    Red on a source without the block: no ``Resume:`` line
    (``StopIteration`` in ``_block``)."""
    from kelp.writers import mark_restart_complete

    cfg = _yaml(tmp_path, ext=".zarr", n_steps=20, numerics=RESUME_KEYS)
    rec = _record(cfg)
    traj = _store(tmp_path / "out.zarr", 8, rec)
    restart = str(tmp_path / "out_restart.nc")

    # no checkpoint yet
    block = _block(_info(cfg))
    assert block == [
        "  Resume:            numerics.resume auto, max wall 55 min",
        f"    restart file:    {restart}",
        "    last checkpoint: none",
        f"    trajectories:    {traj}",
        "    state:           no checkpoint: the next run starts at step 0",
    ]

    _restart(restart, step_i=13, n_records=7, record=rec)
    block = _block(_info(cfg))
    assert block == [
        "  Resume:            numerics.resume auto, max wall 55 min",
        f"    restart file:    {restart}",
        "    last checkpoint: global step 13 (steps done 14 of 20, left 6)",
        f"    trajectories:    {traj}, 7 records at the checkpoint (the store holds 8; "
        "the next run truncates it)",
        "    state:           resumable",
    ]

    mark_restart_complete(restart)
    assert _block(_info(cfg))[-1] == "    state:           run complete (exit 0 without work)"

    # a changed run-defining key wins over "run complete"
    _edit(cfg, "numerics", dt=1800.0)
    state = _block(_info(cfg))[-1]
    assert state.startswith("    state:           not resumable: run.numerics.dt "), state
    assert "3600" in state and "1800" in state

    # the outputs section is compared too (data.particle_offset is not in
    # the run section)
    _edit(cfg, "numerics", dt=3600.0)
    assert _block(_info(cfg))[-1] == "    state:           run complete (exit 0 without work)"
    _edit(cfg, "data", particle_offset=5)
    assert _block(_info(cfg))[-1] == (
        "    state:           not resumable: outputs.data.particle_offset is 0 at the "
        "checkpoint, 5 in this configuration")


def test_info_resume_not_resumable_store(tmp_path):
    """A store of another run (no ``kelp_run_record``) or with fewer records
    than the checkpoint makes the state ``not resumable`` with the reason of
    ``verify_checkpoint``; an incomplete restart file too."""
    cfg = _yaml(tmp_path, ext=".zarr", n_steps=20, numerics=RESUME_KEYS)
    rec = _record(cfg)
    restart = _restart(tmp_path / "out_restart.nc", step_i=13, n_records=7, record=rec)

    _store(tmp_path / "out.zarr", 5, rec)
    block = _block(_info(cfg))
    assert block[3] == f"    trajectories:    {tmp_path / 'out.zarr'}, 7 records at the " \
                       "checkpoint (the store holds 5)"
    assert block[-1].startswith("    state:           not resumable: the trajectory store ")
    assert "holds 5 records, the checkpoint 7" in block[-1]

    _store(tmp_path / "out.zarr", 8, "{}")
    assert "a store of another run" in _block(_info(cfg))[-1]

    import netCDF4
    with netCDF4.Dataset(restart, "a") as ds:
        ds.variables["restart_valid"][...] = 0
    block = _block(_info(cfg))
    assert block[2] == "    last checkpoint: not complete"
    assert block[-1].startswith("    state:           not resumable: the checkpoint ")
    assert "is not complete" in block[-1]


def test_info_resume_statistics(tmp_path):
    """With statistics the restart is the statistics restart and the block
    names the store and the generation the checkpoint holds."""
    from kelp.resume import run_destinations
    from kelp.core.config import load_config
    from kelp.statistics.store import StatisticsStore

    cfg = _yaml(tmp_path, ext=".zarr", n_steps=20, numerics={"resume": "auto"},
                statistics=COUNTS)
    config = load_config(str(cfg))
    dests = run_destinations(config, config.data.output_path, trajectories=True)
    rec = _record(cfg)
    traj = _store(tmp_path / "out.zarr", 4, rec)
    store = StatisticsStore.create(dests.statistics, {})
    store.commit_generation(3, covered=(0, 7), dense={}, coords={}, item_attrs={},
                            tables={}, coverage={})
    _restart(dests.restart, step_i=7, n_records=4, record=rec,
             statistics={"format": 3, "store_uuid": store.uuid, "generation": 3})
    block = _block(_info(cfg))
    assert block == [
        "  Resume:            numerics.resume auto, no max wall",
        f"    restart file:    {dests.restart}",
        "    last checkpoint: global step 7 (steps done 8 of 20, left 12)",
        f"    trajectories:    {traj}, 4 records at the checkpoint",
        f"    statistics:      {dests.statistics}, generation 3 (complete)",
        "    state:           resumable",
    ]
    import shutil
    shutil.rmtree(os.path.join(dests.statistics, "gen_000003"))
    block = _block(_info(cfg))
    assert block[4] == f"    statistics:      {dests.statistics}, generation 3 (not complete)"
    assert block[-1].startswith("    state:           not resumable: ")
    assert "generation 3 is not complete" in block[-1]


def test_info_resume_flag_and_refusals(tmp_path):
    """``kelp info --resume`` prints the block for a config without the keys;
    ``time.num_runs > 1`` and a run without a destination print the resume
    mode refusal as the state."""
    cfg = _yaml(tmp_path, ext=".zarr", n_steps=20)
    assert "Resume:" not in _info(cfg)
    block = _block(_info(cfg, "--resume"))
    assert block[0] == ("  Resume:            numerics.resume never, no max wall "
                        "(a run without --resume starts at step 0)")
    assert block[-1] == "    state:           no checkpoint: the next run starts at step 0"

    _edit(cfg, "time", num_runs=2, run_interval=1)
    block = _block(_info(cfg, "--resume"))
    assert len(block) == 2
    assert block[-1].startswith("    state:           not resumable: ")
    assert "time.num_runs" in block[-1]

    _edit(cfg, "time", num_runs=1)
    _edit(cfg, "data", output_path="")
    block = _block(_info(cfg, "--resume"))
    assert block[-1].startswith("    state:           not resumable: resume mode ")
    assert "needs a destination" in block[-1]


def test_info_steps_unknown(tmp_path):
    """Without a known step count the line says ``left unknown``."""
    cfg = _yaml(tmp_path, ext=".zarr", n_steps=20, numerics=RESUME_KEYS)
    rec = _record(cfg)
    _store(tmp_path / "out.zarr", 3, rec)
    _restart(tmp_path / "out_restart.nc", step_i=2, n_records=3, record=rec)
    doc = yaml.safe_load(cfg.read_text())
    doc["time"].pop("n_steps")
    doc["time"]["end_date"] = "2001-01-31T20:00:00"
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False))
    block = _block(_info(cfg))
    assert block[2] == "    last checkpoint: global step 2 (steps done 3, left unknown)"


def test_info_without_keys_unchanged(tmp_path):
    """A config without the resume keys prints no ``Resume:`` line."""
    cfg = _yaml(tmp_path, ext=".zarr", n_steps=20)
    text = _info(cfg)
    assert "Resume" not in text and "restart file" not in text


def test_info_still_imports_no_tracking(tmp_path):
    """``kelp info`` on a resume-mode config with a checkpoint imports
    neither ``kelp.tracking`` nor the integrators (fresh interpreter)."""
    cfg = _yaml(tmp_path, ext=".zarr", n_steps=20, numerics=RESUME_KEYS)
    rec = _record(cfg)
    _store(tmp_path / "out.zarr", 8, rec)
    _restart(tmp_path / "out_restart.nc", step_i=13, n_records=7, record=rec)
    code = ("import sys\n"
            "from kelp.cli.main import main\n"
            f"rc = main(['info', {str(cfg)!r}])\n"
            "heavy = [m for m in ('kelp.tracking', "
            "'kelp.numerics.integrators') if m in sys.modules]\n"
            "print('RC', rc, 'IMPORTED', heavy)\n")
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "RC 0 IMPORTED []" in out.stdout, (out.stdout, out.stderr)
    assert "state:           resumable" in out.stdout, out.stdout
