"""The folder of the generated drivers (``kelp.backends.numba.driver_gen``).

The drivers of the physics modules are written beside the run, never into
the home folder: ``KELP_GENERATED_DIR`` when set, else ``kelp_generated/`` in
the run folder, else ``$NUMBA_CACHE_DIR/kelp_generated``, else a refusal.
Numba keeps the compiled code of a driver under ``NUMBA_CACHE_DIR`` when it is
set, else in the ``__pycache__`` folder beside the driver.

Every test points ``HOME`` and ``XDG_CACHE_HOME`` at an empty folder of its
own and checks at teardown that the folder is still empty; ``KELP_GENERATED_DIR``
is unset unless a test sets it, so the run folder decides.  Each test names in
its docstring the mutant that turns it red.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numba
import numpy as np
import pytest

from kelp.api import KernelSpec
from kelp.backends.numba import driver_gen as dg
from kelp.backends.numba.driver_gen import FILE_PREFIX, SumDriver, SumLayout, bind_kernel
from tests._physics_settling import settling_velocity

REPO = Path(__file__).resolve().parents[1]
JIT_OFF = bool(numba.config.DISABLE_JIT)
jit_only = pytest.mark.skipif(JIT_OFF, reason="tests the compiled code (NUMBA_DISABLE_JIT=1)")

DAY = 86400.0
LAYOUT = SumLayout(particle=("d_eq", "rho_p", "rho_w", "nu_w"))


def _settling_kernel():
    return bind_kernel(KernelSpec("vertical_velocity", settling_velocity,
                                  ("d_eq", "rho_p", "rho_w", "nu_w"), ("dw",)), 40)


def _call(driver: SumDriver) -> np.ndarray:
    n = 8
    particle = {"d_eq": np.full(n, 2.0e-4), "rho_p": np.full(n, 1050.0),
                "rho_w": np.full(n, 1025.0), "nu_w": np.full(n, 1.0e-6)}
    return driver(np.ones(n, dtype=np.bool_), particle, np.empty(n))


def _sources_in_repository():
    found = []
    for root, dirs, files in os.walk(REPO):
        if Path(root) == REPO:
            dirs[:] = [d for d in dirs if d not in (".tmp", ".git")]
        found += [Path(root) / f for f in files if f.startswith(FILE_PREFIX)]
    return found


def _numba_index_files(root: Path):
    return sorted(p for p in root.rglob("*.nbi"))


@pytest.fixture(autouse=True)
def empty_home(tmp_path_factory, monkeypatch):
    """An empty home folder and cache home; no folder chosen by the caller."""
    home = tmp_path_factory.mktemp("home")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CACHE_HOME", str(home))
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    yield home
    assert sorted(home.rglob("*")) == [], "something was written into the home folder"
    leaked = _sources_in_repository()
    assert not leaked, f"generated files in the repository: {leaked}"


# ---------------------------------------------------------------------------
# The order
# ---------------------------------------------------------------------------


def test_folder_order(tmp_path, monkeypatch, empty_home):
    """With neither ``KELP_GENERATED_DIR`` nor ``NUMBA_CACHE_DIR`` and no run
    folder, ``generated_dir`` refuses, naming ``KELP_GENERATED_DIR``;
    ``NUMBA_CACHE_DIR/kelp_generated`` without a run folder; the run folder's
    ``kelp_generated`` over ``NUMBA_CACHE_DIR``; ``KELP_GENERATED_DIR`` over a
    run folder.  ``resolve_generated_dir`` gives the same folder in each case
    (``None`` for the refusal) and creates nothing; the home folder stays empty.

    Mutants: the home fallback kept -> red (no refusal, the home folder
    written); ``NUMBA_CACHE_DIR`` before the run folder -> red; a ``mkdir`` in
    ``resolve_generated_dir`` -> red.
    """
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    with pytest.raises(RuntimeError, match=r"neither KELP_GENERATED_DIR nor NUMBA_CACHE_DIR "
                                           r"is set; set KELP_GENERATED_DIR to a writable folder"):
        dg.generated_dir()
    assert sorted(empty_home.rglob("*")) == []
    assert dg.resolve_generated_dir() is None
    assert dg.resolve_generated_dir(None) is None

    numba_dir, run, kelp_dir = tmp_path / "numba", tmp_path / "run", tmp_path / "kelp"
    cases = [
        ({"NUMBA_CACHE_DIR": numba_dir}, None, numba_dir / "kelp_generated"),
        ({}, run, run / "kelp_generated"),
        ({"NUMBA_CACHE_DIR": numba_dir}, run, run / "kelp_generated"),
        ({"NUMBA_CACHE_DIR": numba_dir, "KELP_GENERATED_DIR": kelp_dir}, run, kelp_dir),
        ({"KELP_GENERATED_DIR": kelp_dir}, None, kelp_dir),
    ]
    for env, run_folder, expected in cases:
        for name in ("NUMBA_CACHE_DIR", "KELP_GENERATED_DIR"):
            if name in env:
                monkeypatch.setenv(name, str(env[name]))
            else:
                monkeypatch.delenv(name, raising=False)
        expected = expected.resolve()
        resolved = dg.resolve_generated_dir(run_folder)
        assert resolved == expected, (env, run_folder)
        assert not expected.exists(), f"resolve_generated_dir created {expected}"
        assert dg.generated_dir(run_folder) == expected and expected.is_dir()
        expected.rmdir()
    assert sorted(empty_home.rglob("*")) == []


def test_folder_variables(tmp_path, monkeypatch, empty_home):
    """An empty variable counts as unset; a folder given relative is made
    absolute; ``KELP_GENERATED_DIR`` and ``NUMBA_CACHE_DIR`` are expanded (a
    leading tilde is the home folder); ``XDG_CACHE_HOME`` is never read.

    Mutants: an empty ``KELP_GENERATED_DIR`` taken as a folder -> red (the
    current folder); the run folder used without ``kelp_generated`` -> red.
    """
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KELP_GENERATED_DIR", "")
    monkeypatch.setenv("NUMBA_CACHE_DIR", "")
    assert dg.resolve_generated_dir() is None
    assert dg.resolve_generated_dir(Path("rel")) == tmp_path.resolve() / "rel" / "kelp_generated"
    assert dg.resolve_generated_dir("rel") == tmp_path.resolve() / "rel" / "kelp_generated"
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(Path("~") / "nc"))
    assert dg.resolve_generated_dir() == empty_home.resolve() / "nc" / "kelp_generated"
    monkeypatch.setenv("KELP_GENERATED_DIR", str(Path("~") / "gen"))
    assert dg.resolve_generated_dir(tmp_path / "run") == empty_home.resolve() / "gen"
    monkeypatch.setenv("KELP_GENERATED_DIR", "")
    monkeypatch.setenv("NUMBA_CACHE_DIR", "")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert dg.resolve_generated_dir() is None
    with pytest.raises(RuntimeError, match="set KELP_GENERATED_DIR"):
        dg.generated_dir()
    assert not (tmp_path / "xdg").exists()
    assert dg.RUN_FOLDER_NAME == "kelp_generated"


def test_driver_without_a_folder_refused(tmp_path, monkeypatch, empty_home):
    """A driver built without a folder takes ``generated_dir()``: with neither
    variable set it is refused before any file is written; with
    ``NUMBA_CACHE_DIR`` set it lands in ``$NUMBA_CACHE_DIR/kelp_generated``.

    Mutant: ``build`` falling back to the current folder or the home folder
    -> red.
    """
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="no folder for the generated drivers"):
        SumDriver([_settling_kernel()], LAYOUT)
    assert sorted(tmp_path.rglob("*")) == []
    numba_dir = tmp_path / "numba"
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(numba_dir))
    driver = SumDriver([_settling_kernel()], LAYOUT)
    assert driver.path.parent == (numba_dir / "kelp_generated").resolve()


# ---------------------------------------------------------------------------
# Where Numba puts the compiled code
# ---------------------------------------------------------------------------


@jit_only
def test_compiled_code_beside_the_driver(tmp_path, monkeypatch, empty_home):
    """Without ``NUMBA_CACHE_DIR``, a driver built into ``generated_dir(run)``
    and called once leaves ``run/kelp_generated/kelp_gen_drv_<fp>.py`` and
    Numba's index and data files in ``run/kelp_generated/__pycache__``;
    nothing in the home folder, nothing new in the source tree.

    Mutant: the driver built into ``generated_dir(None)`` -> red (refused:
    no variable is set).
    """
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    monkeypatch.setattr(numba.config, "CACHE_DIR", "")
    src_before = _numba_index_files(REPO / "src")
    run = tmp_path / "run"
    driver = SumDriver([_settling_kernel()], LAYOUT, folder=dg.generated_dir(run))
    _call(driver)
    assert driver.drive.stats.cache_misses, "the driver was not compiled here"
    folder = (run / "kelp_generated").resolve()
    assert driver.path == folder / f"{FILE_PREFIX}{driver.fingerprint}.py"
    stem = f"{FILE_PREFIX}{driver.fingerprint}"
    assert sorted((folder / "__pycache__").glob(f"{stem}.*.nbi"))
    assert sorted((folder / "__pycache__").glob(f"{stem}.*.nbc"))
    assert _numba_index_files(REPO / "src") == src_before


@jit_only
def test_compiled_code_under_numba_cache_dir(tmp_path, monkeypatch, empty_home):
    """With ``NUMBA_CACHE_DIR`` set, the driver file is still in the run
    folder, and Numba's index and data files go under ``NUMBA_CACHE_DIR``,
    none into ``run/kelp_generated/__pycache__``.

    Mutant: the driver built into ``generated_dir(None)`` -> red (the file
    in ``$NUMBA_CACHE_DIR/kelp_generated``).
    """
    numba_dir = tmp_path / "numba"
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(numba_dir))
    monkeypatch.setattr(numba.config, "CACHE_DIR", str(numba_dir))
    run = tmp_path / "run"
    driver = SumDriver([_settling_kernel()], LAYOUT, folder=dg.generated_dir(run))
    _call(driver)
    assert driver.drive.stats.cache_misses, "the driver was not compiled here"
    folder = (run / "kelp_generated").resolve()
    assert driver.path == folder / f"{FILE_PREFIX}{driver.fingerprint}.py"
    stem = f"{FILE_PREFIX}{driver.fingerprint}"
    assert sorted(numba_dir.rglob(f"{stem}.*.nbi"))
    assert sorted(numba_dir.rglob(f"{stem}.*.nbc"))
    assert sorted(folder.rglob("*.nbi")) == [] and sorted(folder.rglob("*.nbc")) == []


# ---------------------------------------------------------------------------
# The run folder shared, the cleanup
# ---------------------------------------------------------------------------


def test_run_folder_shared(tmp_path, monkeypatch):
    """Two drivers of the same kernels built for one run folder (two
    realizations, two shards, two legs) share one file: ``created`` true then
    false; a second run folder gets its own file.

    Mutant: the run folder used without ``kelp_generated`` -> red.
    """
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    first = SumDriver([_settling_kernel()], LAYOUT, folder=dg.generated_dir(tmp_path / "a"))
    again = SumDriver([_settling_kernel()], LAYOUT, folder=dg.generated_dir(tmp_path / "a"))
    folder = (tmp_path / "a" / "kelp_generated").resolve()
    assert first.created is True and again.created is False
    assert first.path == again.path == folder / f"{FILE_PREFIX}{first.fingerprint}.py"
    assert sorted(folder.glob("*.py")) == [first.path]
    other = SumDriver([_settling_kernel()], LAYOUT, folder=dg.generated_dir(tmp_path / "b"))
    assert other.created is True and other.fingerprint == first.fingerprint
    assert other.path == (tmp_path / "b" / "kelp_generated").resolve() / first.path.name
    assert not (tmp_path / "numba" / "kelp_generated").exists()


def test_clean_generated_needs_a_folder(tmp_path, monkeypatch, empty_home):
    """``clean_generated`` without a folder refuses unless
    ``KELP_GENERATED_DIR`` is set, then cleans that folder by the usual rule;
    ``NUMBA_CACHE_DIR`` alone is still refused and its drivers stay.

    Mutant: falling back to ``generated_dir()`` -> red (the drivers under
    ``NUMBA_CACHE_DIR`` removed, no refusal).
    """
    now = time.time()
    fp = "0123456789abcdef0123456789abcdef"

    def old_driver(folder: Path) -> Path:
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{FILE_PREFIX}{fp}.py"
        path.write_text("x = 1\n")
        t = now - 31 * DAY
        os.utime(path, (t, t))
        return path

    message = (r"clean_generated needs a folder: pass the run's kelp_generated folder "
               r"or set KELP_GENERATED_DIR")
    numba_old = old_driver(tmp_path / "numba" / "kelp_generated")
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba"))
    with pytest.raises(ValueError, match=message):
        dg.clean_generated(now=now)
    assert numba_old.exists()
    monkeypatch.delenv("NUMBA_CACHE_DIR")
    with pytest.raises(ValueError, match=message):
        dg.clean_generated(now=now)
    kelp_old = old_driver(tmp_path / "kelp")
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "kelp"))
    assert dg.clean_generated(now=now) == (kelp_old.resolve(),)
    assert not kelp_old.exists() and numba_old.exists()
    monkeypatch.setenv("KELP_GENERATED_DIR", "")
    with pytest.raises(ValueError, match=message):
        dg.clean_generated(now=now)
