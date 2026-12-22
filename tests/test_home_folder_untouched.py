"""A configured run with a physics module writes nothing into the home folder.

The run goes in a fresh Python process whose home folder and cache home are
an empty folder, with neither ``NUMBA_CACHE_DIR`` nor ``KELP_GENERATED_DIR``
set (a caller's ``KELP_GENERATED_DIR`` would win over the run folder).  KELP
is imported from a copy of ``src/kelp`` in ``tmp_path``, so its own compiled
kernels are cached in the copy's ``__pycache__`` folders and never in the
repository.  The generated drivers and their compiled code must land in the
run's ``kelp_generated/`` folder.  Slow: the process compiles every kernel a
3-D run uses (about one to three minutes); it prints the time of the whole
run and of the first call of each generated driver (its compile).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numba
import pytest

from tests import _column_runs as cr

REPO = Path(__file__).resolve().parents[1]

#: the process: registers ``sinker``, times the first call of each generated
#: driver and the whole ``kelp run``, prints one JSON line
_SCRIPT = '''\
import json
import sys
import time

import kelp
from kelp.backends.numba import hook_drivers
from kelp.cli.main import main
from kelp.engine import registry
from tests._module_column import Sinker

registry.register_module(Sinker)
first = {}


def _timed(cls, label):
    call = cls.__call__

    def timed(self, *args, **kwargs):
        if label in first:
            return call(self, *args, **kwargs)
        start = time.perf_counter()
        out = call(self, *args, **kwargs)
        first[label] = time.perf_counter() - start
        return out

    cls.__call__ = timed


_timed(hook_drivers.InitDriver, "init_first_call_s")
_timed(hook_drivers.ColumnDriver, "column_first_call_s")
start = time.perf_counter()
rc = main(["run", sys.argv[1]])
print("KELP_TIMES " + json.dumps(dict(first, run_s=time.perf_counter() - start, rc=rc,
                                      kelp_file=kelp.__file__)))
sys.exit(rc)
'''


def _repository_files():
    """Compiled and generated files in the repository (``.git`` and ``.tmp`` left out)."""
    found = set()
    for root, dirs, files in os.walk(REPO):
        if Path(root) == REPO:
            dirs[:] = [d for d in dirs if d not in (".git", ".tmp")]
        found |= {str(Path(root) / f) for f in files
                  if f.endswith((".nbi", ".nbc", ".pyc")) or f.startswith("kelp_gen_drv_")}
    return found


@pytest.mark.slow
@pytest.mark.skipif(bool(numba.config.DISABLE_JIT),
                    reason="tests where the compiled code goes (NUMBA_DISABLE_JIT=1)")
def test_home_folder_untouched(tmp_path):
    """A ``sinker`` run (``draw: true``, ``n_sub: 2``, ``bottom: to_settled``,
    the ``A_z`` kick on) in a fresh process: afterwards the home folder is
    empty, ``run/kelp_generated`` holds the two driver files and Numba's
    index files in its ``__pycache__``, and the repository gained no
    compiled or generated file.

    Mutant: the earlier default of the driver folder (``kelp/generated``
    under ``XDG_CACHE_HOME``, the run folder ignored) -> red (the drivers
    in the home folder)."""
    home = tmp_path / "home"
    home.mkdir()
    pkg = tmp_path / "pkg"
    shutil.copytree(REPO / "src" / "kelp", pkg / "kelp",
                    ignore=shutil.ignore_patterns("__pycache__"))
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path / "run", mesh, data,
                    diffusion={"enabled": True, "az_enabled": True, "az_const": 1.0e-3,
                               "seed": 11},
                    modules={"sinker": {"w": 4.0e-3, "draw": True, "n_sub": 2,
                                        "bottom": "to_settled"}})
    script = tmp_path / "run_sinker.py"
    script.write_text(_SCRIPT, encoding="utf-8")
    env = {k: v for k, v in os.environ.items()
           if k not in ("NUMBA_CACHE_DIR", "KELP_GENERATED_DIR", "NUMBA_DISABLE_JIT")}
    env.update(HOME=str(home), XDG_CACHE_HOME=str(home), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(pkg), str(REPO)]))
    before = _repository_files()
    proc = subprocess.run([sys.executable, str(script), str(cfg)], cwd=str(tmp_path), env=env,
                          capture_output=True, text=True, timeout=3600)
    assert proc.returncode == 0, proc.stdout[-4000:] + proc.stderr[-4000:]
    line = [ln for ln in proc.stdout.splitlines() if ln.startswith("KELP_TIMES ")]
    assert len(line) == 1, proc.stdout[-4000:]
    times = json.loads(line[0][len("KELP_TIMES "):])
    print(f"cold compile: whole run {times['run_s']:.1f} s, first call of the init driver "
          f"{times['init_first_call_s']:.1f} s, of the column driver "
          f"{times['column_first_call_s']:.1f} s")
    assert Path(times["kelp_file"]).resolve().is_relative_to(pkg.resolve()), times

    assert sorted(home.rglob("*")) == [], "something was written into the home folder"
    folder = tmp_path / "run" / "kelp_generated"
    drivers = sorted(folder.glob("kelp_gen_drv_*.py"))
    assert len(drivers) == 2, sorted(folder.rglob("*"))
    for driver in drivers:
        assert sorted((folder / "__pycache__").glob(f"{driver.stem}.*.nbi")), driver
        assert sorted((folder / "__pycache__").glob(f"{driver.stem}.*.nbc")), driver
    assert sorted(pkg.rglob("*.nbi")), "KELP's own kernels were not cached in the copy"
    assert _repository_files() == before, sorted(_repository_files() - before)
