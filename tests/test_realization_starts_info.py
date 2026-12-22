"""``kelp info`` and ``kelp run`` refuse one realization start with one message.

Under ``time.on_exhausted: stop`` a later realization (``start_time_idx +
k * run_interval``) that starts outside the records is refused by the run
before any output, and by ``kelp info`` with the same message
(``kelp.readers.refuse_realization_starts``); under ``cycle`` the start wraps
and both accept it. The runs use the synthetic z-level case of
``tests/_column_runs`` (eight hourly records).
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests import _column_runs as cr

REPO = Path(__file__).resolve().parents[1]

#: the built-in modules of the configured case (``None``: a run without modules)
MODULES = {"dvm": {"rule": "fixed_band", "w_down": 0.001, "w_up": 0.001, "band": [10.0, 20.0]},
           "buoyancy": {"w_sink": {"source": "constant", "value": 0.001},
                        "surface_outcome": "to_surfaced", "bed_outcome": "to_settled"}}
REFUSAL = ("realization 1 of time.num_runs = 2 (time.run_interval = 8) starts at time index 8, "
           "outside the records [0, 8) of the forcing (on_exhausted: stop); lower num_runs or "
           "run_interval, move the start, or set on_exhausted: cycle")


def _config(tmp_path, modules, on_exhausted):
    mesh, data = cr.zlevel_case(tmp_path / "fixture")
    return cr.config(tmp_path / "run", mesh, data, modules=modules, n_steps=3,
                     numerics={"dt": 600.0}, integrator="euler",
                     time_={"num_runs": 2, "run_interval": 8, "on_exhausted": on_exhausted})


def _call(command, cfg):
    from kelp.cli.main import main
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = main([command, str(cfg)])
        except ValueError as exc:
            rc = exc
    return rc, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("modules", [MODULES, None], ids=["modules", "plain"])
def test_later_start_off_the_records_is_refused_by_info_and_run(tmp_path, modules):
    """Realization 1 starts at index 8 of 8 records: ``kelp info`` prints the run's
    message and exits 1, the run raises it and writes nothing. On the old source
    ``kelp info`` clipped the start to index 7 and exited 0."""
    cfg = _config(tmp_path, modules, "stop")
    rc, _out, err = _call("info", cfg)
    assert rc == 1 and f"error: {REFUSAL}" in err.splitlines(), (rc, err)
    rc, _out, _err = _call("run", cfg)
    assert isinstance(rc, ValueError) and str(rc) == REFUSAL, rc
    assert not list(cfg.parent.glob("out*")), sorted(p.name for p in cfg.parent.iterdir())


@pytest.mark.parametrize("modules", [MODULES, None], ids=["modules", "plain"])
def test_later_start_wraps_under_cycle_in_info_and_run(tmp_path, modules):
    """The same starts under ``on_exhausted: cycle``: realization 1 wraps to record 0;
    ``kelp info`` and the run accept them (two trajectory files)."""
    cfg = _config(tmp_path, modules, "cycle")
    rc, out, err = _call("info", cfg)
    assert rc == 0 and "error:" not in err, (rc, err)
    if modules is not None:
        assert "Modules:" in out
    rc, _out, _err = _call("run", cfg)
    assert rc in (0, None), rc
    assert sorted(p.name for p in cfg.parent.glob("out_r*.nc")) == ["out_r0.nc", "out_r1.nc"]


def test_info_refusal_imports_no_tracking_loop(tmp_path):
    """``kelp info`` refuses the start without importing ``kelp.tracking``."""
    cfg = _config(tmp_path, MODULES, "stop")
    code = ("import sys\n"
            "from kelp.cli.main import main\n"
            f"rc = main(['info', {str(cfg)!r}])\n"
            "print('RC', rc, 'IMPORTED', 'kelp.tracking' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=str(REPO), env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)})
    assert "RC 1 IMPORTED False" in out.stdout, (out.stdout, out.stderr)
    assert f"error: {REFUSAL}" in out.stderr, out.stderr
