"""How ``kelp run`` ends: a refusal is one line ``error: ...`` and exit status 1, as in ``kelp info``;
an error that is no refusal keeps its traceback."""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from kelp.cli import main as cli
from tests import _shelf_case as shelf
from tests._shelf_case import kelp


def _config(tmp_path, **sections):
    return shelf.config(shelf.build(tmp_path), tmp_path / "run", [[0.5, 60.2, 5.0]], n_steps=2, **sections)


def test_refusal_in_a_process_of_its_own(tmp_path):
    cfg = _config(tmp_path, numerics={"uv_interp": "leastsq"})
    done = subprocess.run([sys.executable, "-m", "kelp.cli.main", "run", str(cfg)], text=True,
                          capture_output=True, env=dict(os.environ))
    assert done.returncode == 1, done.stderr
    assert "Traceback" not in done.stderr, done.stderr
    assert done.stderr.splitlines()[-1].startswith("error: "), done.stderr
    assert "'leastsq'" in done.stderr.splitlines()[-1]


def test_refusal_of_the_configuration_file(tmp_path):
    done = kelp("run", _config(tmp_path, numerics={"integrator": "rk9"}))
    assert done.code == 1
    assert done.err.startswith("error: ") and "rk9" in done.err, done.err


def test_key_error_without_quotes(tmp_path):
    done = kelp("run", _config(tmp_path, mesh={"type": "no_such_model"}))
    assert done.code == 1
    assert done.err.splitlines()[-1].startswith("error: No reader registered for"), done.err


def _broken(monkeypatch, error):
    """``run_tracking`` fails with what ``error`` does."""
    import kelp.tracking
    monkeypatch.setattr(kelp.tracking, "run_tracking", error)


def test_an_error_of_numpy_is_raised(tmp_path, monkeypatch):
    """NumPy's ValueError has blanks and no frame of its own: the innermost frame is KELP's."""
    _broken(monkeypatch, lambda config, **_: np.zeros(3).reshape(2, 2))
    with pytest.raises(ValueError, match="cannot reshape"):
        kelp("run", _config(tmp_path))


def test_numpy_error_inside_kelp_is_no_refusal():
    """A ValueError with blanks whose innermost frame is a function of KELP that has no ``raise``."""
    from kelp.core.rotation import rotate_vectors
    with pytest.raises(ValueError, match="could not be broadcast") as exc:
        rotate_vectors(np.zeros(2), np.zeros(3), np.zeros(2), np.zeros(2), np.eye(3))
    assert exc.traceback[-1].frame.f_globals["__name__"] == "kelp.core.rotation"
    assert not cli._refused_by_kelp(exc.value)


def test_a_missing_file_is_raised(tmp_path):
    cfg = _config(tmp_path, data={"ncinput": str(tmp_path / "nowhere")})
    with pytest.raises(FileNotFoundError):
        kelp("run", cfg)
