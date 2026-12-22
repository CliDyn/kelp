"""The kernel input ``const_int.<name>``: a run constant of the module read as an ``int64``.

A kernel uses it as the bound of ``ops.fori_loop``, which needs an integer in compiled code
and in plain Python.  The value stays a float64 run constant under the one key it shares with
``const.<name>``, so a driver that reads no ``const_int.`` input keeps its text.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from kelp.api import KernelSpec
from kelp.backends.numba import hook_drivers as hd
from kelp.backends.numba.driver_gen import bind_kernel
from kelp.engine import registry
from tests import _column_mesh as cm
from tests import _const_int_probe as cip
from tests._info_refusal import info_error
from tests._module_probe import make_module
from tests.test_primary_passive import _run


@pytest.fixture(autouse=True)
def _probe(monkeypatch):
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(cip.ConstIntProbe)


def _config(tmp_path, **settings) -> Path:
    mesh, data = cm.column_files(tmp_path, [0.0, 10.0, 25.0, 50.0], n_time=6)
    return cm.column_config(tmp_path, mesh, data, cm.seed_rows([5.0, 20.0]), dt=3600.0,
                            n_steps=4, modules={"const_int_probe": settings})


def _loop_count_run(folder) -> None:
    """A column run whose kernel makes ``n = 3`` passes in every step."""
    traj = _run(_config(Path(folder)))
    count = traj["cip_count"]
    assert count.shape == (2, 4) or count.shape == (2, 5)
    np.testing.assert_array_equal(count[:, -4:], 3.0)


def test_const_int_loop_count(tmp_path):
    """The loop makes ``n`` passes, compiled and with the JIT off (a new process).
    Mutant: ``consts[j]`` rendered without ``np.int64`` -> ``range`` refuses the float in
    plain Python -> red."""
    _loop_count_run(tmp_path / "here")
    code = ("import sys\n"
            "from kelp.engine.registry import register_module\n"
            "from tests._const_int_probe import ConstIntProbe\n"
            "from tests.test_const_int_input import _loop_count_run\n"
            "register_module(ConstIntProbe)\n"
            "_loop_count_run(sys.argv[1])\n")
    env = {**os.environ, "NUMBA_DISABLE_JIT": "1", "PYTHONPATH": os.pathsep.join(
        [str(Path(registry.__file__).parents[2]), str(Path(__file__).parents[1])])}
    done = subprocess.run([sys.executable, "-c", code, str(tmp_path / "nojit")], env=env,
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-3000:]


@pytest.mark.parametrize("settings,text", [
    ({"n": 2.5}, "const_int.n = 2.5 is not an integer; valid: an integral value with |value| "
                 "<= 2**53"),
    ({"n": float(2 ** 53 + 2)}, "const_int.n = 9007199254740994.0 is not an integer; valid: an "
                                "integral value with |value| <= 2**53"),
    ({"read": "missing"}, "const_int.missing is not a run constant of the module; valid: the "
                          "names of its Preflight.constants (n)"),
], ids=["fraction", "magnitude", "missing"])
def test_const_int_refusals(tmp_path, settings, text):
    """A constant that is not integral, one beyond ``2**53`` and one the module does not give
    are refused before any output, in the run and in ``kelp info``.  Mutants: the check of
    integrality, or of the magnitude, dropped -> red."""
    cfg = _config(tmp_path, **settings)
    want = f"modules.const_int_probe: kernel cip_kernel: {text}"
    # ``kelp info`` first: it never starts a loop of ``2**53`` passes
    assert info_error(cfg) == f"modules: {want}"
    with pytest.raises(ValueError) as exc:
        _run(cfg)
    assert str(exc.value) == want
    assert not (tmp_path / "out.nc").exists()


@pytest.mark.parametrize("name", ["const_int.class", "const_int.", "const_int.a b"])
def test_const_int_needs_an_identifier(name):
    """The rest of the name is an identifier and no keyword, as for ``const.``.
    Mutant: the prefix accepted alone -> red."""
    from tests.test_primary_passive import _facts
    registry.register_module(make_module("bad", 50, props=("x",), kernels=(
        KernelSpec("update_state", cip.cip_kernel, (name,), ("x",)),)))
    with pytest.raises(ValueError, match=re.escape(f"input {name!r} is not an input of the hook "
                                                   "update_state")):
        registry.resolve_modules({"bad": {}}, _facts(aux_streams=()))


def _both(a, n):
    return a + n


def test_one_layout_key_for_both_names():
    """``const.n`` and ``const_int.n`` of one module share one entry of ``consts``; the driver
    passes the first as it is and the second as ``np.int64``.  Mutant: a key of its own for
    ``const_int.n`` -> red."""
    kernels = (bind_kernel(KernelSpec("update_state", _both, ("const.n", "const_int.n"),
                                      ("x",)), 103),)
    from kelp.api import PropertySpec
    layout = hd.layout_of(kernels, "update_state",
                          properties=(PropertySpec("x", "float64", initial=0.0),))
    assert layout.constants == ("103:n",) and layout.particle == ()
    words = hd._vocabulary(kernels[0], 0, layout.particle, layout.constants, {})
    assert words["const.n"] == "consts[0]" and words["const_int.n"] == "np.int64(consts[0])"


@pytest.mark.parametrize("name", ["const.a", "const_int.a"])
def test_reserved_array_names(name):
    """A particle array may take neither prefix; the message names both.  Mutant:
    ``const_int.`` not reserved -> red."""
    with pytest.raises(ValueError) as exc:
        hd._check_layout(hd.HookLayout(particle=(name,), constants=()), "update_state", ())
    assert str(exc.value).endswith("const.<name>, const_int.<name>")
    assert repr(name) in str(exc.value)


def test_existing_driver_text_unchanged():
    """A driver whose kernels read no ``const_int.`` input keeps its text: the sha256 pinned
    in ``test_column_solar_inputs`` (their fingerprints: ``test_aux_streams_identity``).
    Mutant: the ``np.int64`` form rendered for every constant -> red."""
    from kelp.engine.preflight import _render
    from tests import test_column_solar_inputs as pins
    drivers = pins._existing_drivers()
    assert sorted(drivers) == sorted(pins.TEXT_SHA256)
    for name, (kernels, hook, kind) in drivers.items():
        source = _render(kernels, hook, kind)[0]
        assert "np.int64(consts" not in source, name
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        assert digest == pins.TEXT_SHA256[name], name
