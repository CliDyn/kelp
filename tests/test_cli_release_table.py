"""``kelp info``: the resolved maximum particle age and the release-pulse table.

The lines follow the "Time range" block, only when ``time.max_age_days``,
``time.release_dates`` or a pulsed release (``time.n_pulses > 1``) is set:

* ``Max age:`` in days and in steps of ``|dt|`` (or a note that the steps are
  known at run start when no step length is known);
* ``Release pulses:`` with one row per pulse — the date or the offset, the
  release step and, with a maximum age, the last step of motion
  (``release step + N - 1``); more than 12 pulses print rows 0-9, ``...`` and
  the last row;
* a refusal of the maximum age, of the release dates or of a sharded pulsed
  release prints ``error: time: <message>`` on stderr and returns 1.

The tracking loop is never imported.  All data are synthetic, in ``tmp_path``.
"""
from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from kelp import tracking
from kelp.cli.main import main as cli_main
from tests._stats_synth import case_2d_config

DATES = ["2001-01-31T00:00", "2001-01-31T06:00", "2001-02-01T00:00"]


def _yaml_config(tmp_path, *, time: dict, dt=3600.0, n_time: int = 80,
                 seed_release=None, statistics=None, data=None,
                 numerics=None) -> Path:
    """A YAML file of the synthetic hourly 2-D case (records stamped from
    2001-01-31T00:00, proleptic Gregorian), with the given ``time`` section."""
    tmp = Path(tmp_path)
    cfg = case_2d_config(tmp, n_particles=2, n_steps=4, n_time=n_time)
    if seed_release is not None:
        rows = [ln.split() for ln in Path(cfg.data.inicloud).read_text().splitlines()]
        Path(cfg.data.inicloud).write_text("".join(
            f"{r[0]} {r[1]} 0.0 {s}\n" for r, s in zip(rows, seed_release)))
    num = {"integrator": "rk2", "temporal_interp": True}
    if dt is not None:
        num["dt"] = float(dt)
    num.update(numerics or {})
    dat = {"ncinput": cfg.data.ncinput, "inicloud": cfg.data.inicloud,
           "output_path": str(tmp / "out.nc"), "time_averaging": "instant"}
    dat.update(data or {})
    doc = {"mode": {"Fdrift2D": True, "Fdrift3D": False, "time_dir": 1.0},
           "numerics": num,
           "mesh": {"type": "fesom2", "meshpath": cfg.mesh.meshpath},
           "data": dat,
           "time": dict(time)}
    if statistics is not None:
        doc["statistics"] = statistics
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _info(path, capsys):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = cli_main(["info", str(path)])
    out = capsys.readouterr()
    return rc, out.out, out.err


def _block(stdout):
    """The lines from ``Max age`` / ``Release pulses`` to the end of the table."""
    lines = stdout.splitlines()
    start = [i for i, ln in enumerate(lines)
             if ln.startswith("  Max age:") or ln.startswith("  Release pulses:")]
    assert start, stdout
    out = []
    for ln in lines[start[0]:]:
        if not (ln.startswith("  Max age:") or ln.startswith("  Release pulses:")
                or ln.startswith("    ")):
            break
        out.append(ln)
    return out


def test_info_max_age_and_dates(tmp_path, capsys):
    """The exact lines for a maximum age of 2 d at dt 3600 s and three dates.

    Red on the source without the lines: no ``Max age`` line in stdout.
    Mutant: ``last step = release step + N`` (the retirement step) prints
    ``last step 48``: red."""
    path = _yaml_config(tmp_path, time={"start_time_idx": 0, "n_steps": 72,
                                        "max_age_days": 2, "release_dates": DATES})
    rc, out, err = _info(path, capsys)
    assert rc == 0, err
    assert _block(out) == [
        "  Max age:           2 d = 48 steps of 3600 s",
        "  Release pulses:    3 at dates (release step, last step of motion):",
        "    pulse 0  2001-01-31T00:00  step 0  last step 47",
        "    pulse 1  2001-01-31T06:00  step 6  last step 53",
        "    pulse 2  2001-02-01T00:00  step 24  last step 71",
    ]
    # the block follows the Time range block
    lines = out.splitlines()
    assert lines.index("  Max age:           2 d = 48 steps of 3600 s") > [
        i for i, ln in enumerate(lines) if ln.startswith("  Time range:")][0]


def test_info_dates_without_max_age_and_seed_column(tmp_path, capsys):
    """Without a maximum age the rows carry no ``last step``; a seed file with
    a fourth column adds one line.

    Mutant: the seed-column line printed whatever the fourth column holds
    (also for all zeros) turns the second case red."""
    path = _yaml_config(tmp_path / "a", time={"start_time_idx": 0, "n_steps": 72,
                                              "release_dates": DATES},
                        seed_release=[0.0, 3600.0])
    rc, out, err = _info(path, capsys)
    assert rc == 0, err
    assert _block(out) == [
        "  Release pulses:    3 at dates (release step):",
        "    pulse 0  2001-01-31T00:00  step 0",
        "    pulse 1  2001-01-31T06:00  step 6",
        "    pulse 2  2001-02-01T00:00  step 24",
        "    (each seed adds its own release_sec from the seed file)",
    ]
    path = _yaml_config(tmp_path / "b", time={"start_time_idx": 0, "n_steps": 72,
                                              "release_dates": DATES},
                        seed_release=[0.0, 0.0])
    rc, out, err = _info(path, capsys)
    assert rc == 0, err
    assert "release_sec" not in out, out


def test_info_interval_table_truncated(tmp_path, capsys):
    """Fourteen pulses every 7200 s: rows 0-9, ``...`` and the row of pulse 13.

    Mutant: no truncation prints 14 rows: red."""
    path = _yaml_config(tmp_path, time={"start_time_idx": 0, "n_steps": 40,
                                        "n_pulses": 14, "pulse_interval": 7200})
    rc, out, err = _info(path, capsys)
    assert rc == 0, err
    rows = [f"    pulse {p}  +{7200 * p} s  step {2 * p}" for p in range(10)]
    assert _block(out) == (["  Release pulses:    14 every 7200 s (release step):"]
                           + rows + ["    ...", "    pulse 13  +93600 s  step 26"])


def test_info_interval_with_max_age(tmp_path, capsys):
    """The interval form with a maximum age of 0.25 d (6 steps)."""
    path = _yaml_config(tmp_path, time={"start_time_idx": 0, "n_steps": 40,
                                        "n_pulses": 2, "pulse_interval": 3600,
                                        "max_age_days": 0.25})
    rc, out, err = _info(path, capsys)
    assert rc == 0, err
    assert _block(out) == [
        "  Max age:           0.25 d = 6 steps of 3600 s",
        "  Release pulses:    2 every 3600 s (release step, last step of motion):",
        "    pulse 0  +0 s  step 0  last step 5",
        "    pulse 1  +3600 s  step 1  last step 6",
    ]


def test_info_max_age_alone(tmp_path, capsys):
    """A maximum age with one pulse prints the age only, no pulse table."""
    path = _yaml_config(tmp_path, time={"start_time_idx": 0, "n_steps": 40,
                                        "max_age_days": 1})
    rc, out, err = _info(path, capsys)
    assert rc == 0, err
    assert _block(out) == ["  Max age:           1 d = 24 steps of 3600 s"]


def test_info_dt_unknown(tmp_path, capsys):
    """Neither ``numerics.dt`` nor a step from the time axis (one record): the
    age in days only, the rows without steps; then the refusal of the run."""
    path = _yaml_config(tmp_path, dt=None, n_time=1,
                        numerics={"temporal_interp": False},
                        time={"start_time_idx": 0, "n_steps": 4,
                              "max_age_days": 2, "n_pulses": 2,
                              "pulse_interval": 7200})
    rc, out, err = _info(path, capsys)
    assert rc == 1
    assert err.startswith("error: Cannot auto-detect dt"), err
    assert _block(out) == [
        "  Max age:           2 d (steps known at run start: numerics.dt not set)",
        "  Release pulses:    2 every 7200 s (steps known at run start: "
        "numerics.dt not set):",
        "    pulse 0  +0 s",
        "    pulse 1  +7200 s",
    ]


def test_info_refusal(tmp_path, capsys):
    """An off-grid date, a maximum age off the step grid and a sharded pulsed
    release: rc 1, stderr starts ``error: time:``.

    Red on the source without the check: rc 0."""
    path = _yaml_config(tmp_path / "a", time={"start_time_idx": 0, "n_steps": 72,
                                              "release_dates": ["2001-01-31T00:30"]})
    rc, out, err = _info(path, capsys)
    assert rc == 1, (out, err)
    assert err.startswith("error: time:"), err
    assert "not a whole number of steps" in err, err

    path = _yaml_config(tmp_path / "b", time={"start_time_idx": 0, "n_steps": 72,
                                              "max_age_days": 0.01})
    rc, out, err = _info(path, capsys)
    assert rc == 1, (out, err)
    assert err.startswith("error: time:"), err
    assert "max_age_days" in err, err

    path = _yaml_config(tmp_path / "c", time={"start_time_idx": 0, "n_steps": 72,
                                              "release_dates": DATES},
                        data={"particle_offset": 0})
    rc, out, err = _info(path, capsys)
    assert rc == 1, (out, err)
    assert err.startswith("error: time:"), err
    assert "cannot be sharded" in err, err

    path = _yaml_config(tmp_path / "d", time={"start_time_idx": 0, "n_steps": 72,
                                              "n_pulses": 2, "pulse_interval": 3600})
    seeds = Path(yaml.safe_load(path.read_text())["data"]["inicloud"])
    seeds.write_text("# kelp particle_offset 4\n" + seeds.read_text())
    rc, out, err = _info(path, capsys)
    assert rc == 1, (out, err)
    assert err.startswith("error: time:") and "cannot be sharded" in err, err


def test_info_dates_past_the_run_window_refused(tmp_path, capsys):
    """A date on step ``n_steps`` lies outside the run window (the clock of
    the run, not the record count, bounds it)."""
    path = _yaml_config(tmp_path, time={"start_time_idx": 0, "n_steps": 24,
                                        "release_dates": DATES})
    rc, out, err = _info(path, capsys)
    assert rc == 1, (out, err)
    assert err.startswith("error: time:") and "outside the run window" in err, err


def test_info_without_keys_unchanged(tmp_path, capsys):
    """A config without the keys and one pulse prints neither line, and the
    seed-offset check stays quiet without a header or ``data.particle_offset``."""
    path = _yaml_config(tmp_path, time={"start_time_idx": 0, "n_steps": 4})
    rc, out, err = _info(path, capsys)
    assert rc == 0, err
    assert "Max age" not in out and "Release pulses" not in out, out


def test_info_still_imports_no_tracking(tmp_path):
    """The fresh-interpreter check of ``kelp info`` on the dates config: the
    tracking loop and the integrators stay unimported."""
    path = _yaml_config(tmp_path, time={"start_time_idx": 0, "n_steps": 72,
                                        "max_age_days": 2, "release_dates": DATES})
    code = ("import sys\n"
            "from kelp.cli.main import main\n"
            f"rc = main(['info', {str(path)!r}])\n"
            "heavy = [m for m in ('kelp.tracking', "
            "'kelp.numerics.integrators') if m in sys.modules]\n"
            "print('RC', rc, 'IMPORTED', heavy)\n")
    out = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", code], capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert out.returncode == 0, out.stderr
    assert "RC 0 IMPORTED []" in out.stdout, (out.stdout, out.stderr)
    assert "Max age:           2 d = 48 steps of 3600 s" in out.stdout, out.stdout


# ---------------------------------------------------------------------------
# the statistics summary: release cohorts and the step length
# ---------------------------------------------------------------------------

GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}


def test_info_cohorts_with_release_dates(tmp_path):
    """The release cohorts of ``kelp info`` follow the dates: three dates at
    steps 0, 6 and 24 in bins of 0.25 d are three cohorts.

    Red on the source without ``release_offsets``: the pulses of the dates are
    not built (``n_pulses > 1`` needs ``pulse_interval > 0`` there), the
    cohort count is unknown and the item line says ``known at run start``."""
    from kelp.core.config import load_config
    from kelp.readers import _open_run_dataset, get_reader
    from kelp.statistics.config import info_lines

    stats = {"grids": GRID,
             "cohorts": {"by": ["release_time"], "release_time": {"bins_days": 0.25}},
             "items": [{"name": "n", "type": "counts", "by": ["cohort"]}]}
    path = _yaml_config(tmp_path, time={"start_time_idx": 0, "n_steps": 72,
                                        "release_dates": DATES}, statistics=stats)
    cfg = load_config(str(path))
    reader = get_reader(cfg.mesh.type)
    ds = _open_run_dataset(reader, reader.load_mesh(cfg.mesh), cfg)
    try:
        line = [ln for ln in info_lines(cfg, ds) if ln.lstrip().startswith("item n ")]
    finally:
        ds.close()
    assert len(line) == 1 and " 3 bins" in line[0], line


class _Entered(Exception):
    def __init__(self, kwargs):
        super().__init__("intercepted")
        self.kwargs = kwargs


def test_info_steps_file_dt_before_detection(tmp_path, monkeypatch):
    """Without ``numerics.dt`` the step length is ``numerics.file_dt`` before
    the one detected from the time axis, as ``run_tracking`` resolves it.

    Red on the source without the fallback: the detected 3600 s."""
    from kelp.core.config import load_config
    from kelp.readers import _open_run_dataset, get_reader
    from kelp.statistics.config import _info_steps

    path = _yaml_config(tmp_path, dt=None, numerics={"file_dt": 1800.0},
                        time={"start_time_idx": 0, "n_steps": 4})
    cfg = load_config(str(path))
    reader = get_reader(cfg.mesh.type)
    ds = _open_run_dataset(reader, reader.load_mesh(cfg.mesh), cfg)
    try:
        n_steps, dt = _info_steps(cfg, ds)
    finally:
        ds.close()

    def _intercept(**kwargs):
        raise _Entered(kwargs)

    monkeypatch.setattr(tracking, "run_single_realization", _intercept)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(_Entered) as got:
            tracking.run_tracking(dataclasses.replace(load_config(str(path))),
                                  verbose=False)
    run_dt = float(got.value.kwargs["numerics"].dt)
    assert run_dt == 1800.0
    assert (n_steps, dt) == (4, run_dt)
