"""No stale compiled physics within one process.

Numba keeps the compiled form of a function registered with
``register_jitable`` for the life of the process.  A driver built after a
physics value changed in memory has a new name, and its first call must
compile the physics afresh from the current code and values: before that
call the driver re-walks its kernels (a change since the build is refused)
and drops Numba's in-process compiled physics
(``ops_numba.forget_compiled_physics``).

Every test gets its own folder of generated files through
``KELP_GENERATED_DIR``; kernel modules are written into ``tmp_path`` under
names no other test uses.  Each test names in its docstring the mutant that
turns it red.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numba
import numpy as np
import pytest

from kelp.api import KernelSpec
from kelp.backends.numba import ops_numba
from kelp.backends.numba.driver_gen import SumDriver, SumLayout, bind_kernel

REPO = Path(__file__).resolve().parents[1]
JIT_OFF = bool(numba.config.DISABLE_JIT)
jit_only = pytest.mark.skipif(JIT_OFF, reason="tests the compiled code (NUMBA_DISABLE_JIT=1)")

SCALE_MODULE = "SCALE = {scale}\n\n\ndef k(x):\n    return x * SCALE\n"


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def generated_folder(tmp_path_factory, monkeypatch):
    """Every test builds into its own folder."""
    folder = tmp_path_factory.mktemp("generated")
    monkeypatch.setenv("KELP_GENERATED_DIR", str(folder))
    return folder


@pytest.fixture
def pkg_root(tmp_path, monkeypatch):
    """A folder on ``sys.path`` for the kernel modules of one test; the
    modules imported from it are dropped at teardown."""
    root = tmp_path / "pkgroot"
    root.mkdir()
    monkeypatch.syspath_prepend(str(root))
    importlib.invalidate_caches()
    before = set(sys.modules)
    yield root
    for name in set(sys.modules) - before:
        mod = sys.modules.get(name)
        if str(getattr(mod, "__file__", "") or "").startswith(str(root)):
            del sys.modules[name]


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    # bytecode is judged by the second and the size of its source: a text of the same
    # length written within one second would leave the old bytecode in use
    Path(importlib.util.cache_from_source(path)).unlink(missing_ok=True)
    return path


def _import(name: str):
    importlib.invalidate_caches()
    return importlib.import_module(name)


def _driver(fn, particle=("x",)):
    kernel = bind_kernel(KernelSpec("vertical_velocity", fn, ("x",), ("dw",)), 40)
    return SumDriver([kernel], SumLayout(particle=tuple(particle)))


def _call(driver, x, active=None, **more):
    out = np.empty(x.shape[0])
    active = np.ones(x.shape[0], dtype=np.bool_) if active is None else active
    return driver(active, {"x": x, **more}, out)


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _child_env(**extra):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONDONTWRITEBYTECODE": "1"}
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _last_json(proc: subprocess.CompletedProcess):
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    assert lines, (proc.stdout[-2000:], proc.stderr[-2000:])
    return json.loads(lines[-1])


CHILD_SCRIPT = '''\
import json, sys
import numpy as np
from kelp.api import KernelSpec
from kelp.backends.numba.driver_gen import SumDriver, SumLayout, bind_kernel
import {module} as mod

kernel = bind_kernel(KernelSpec("vertical_velocity", mod.k, ("x",), ("dw",)), 40)
driver = SumDriver([kernel], SumLayout(particle=("x",)))
out = np.empty(3)
driver(np.ones(3, dtype=np.bool_), {{"x": np.ones(3)}}, out)
stats = driver.drive.stats
print(json.dumps(dict(fingerprint=driver.fingerprint, created=driver.created,
                      hits=sum(stats.cache_hits.values()), misses=sum(stats.cache_misses.values()),
                      value=float(out[0]))))
'''


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------


@jit_only
def test_value_changed_in_memory_recompiles(pkg_root, generated_folder, tmp_path):
    """A module value changed in memory between two builds in one process:
    the second driver computes the new value, and a fresh process whose
    module file has that value loads the same driver from the cache and
    computes the same.

    Mutant: ``forget_compiled_physics`` a no-op -> red: the second driver
    links the callee compiled for the first (2.0), writes it to the cache
    under the new name, and the fresh process loads 2.0.
    """
    path = _write(pkg_root / "rc_scale_mod.py", SCALE_MODULE.format(scale="2.0"))
    mod = _import("rc_scale_mod")
    first = _driver(mod.k)
    assert _call(first, np.ones(3))[0] == 2.0
    mod.SCALE = 5.0
    second = _driver(mod.k)
    assert second.fingerprint != first.fingerprint and second.created
    in_process = float(_call(second, np.ones(3))[0])

    _write(path, SCALE_MODULE.format(scale="5.0"))
    script = _write(tmp_path / "child.py", CHILD_SCRIPT.format(module="rc_scale_mod"))
    env = _child_env(KELP_GENERATED_DIR=generated_folder,
                     NUMBA_CACHE_DIR=os.path.abspath(numba.config.CACHE_DIR or tmp_path / "numba"))
    env["PYTHONPATH"] = os.pathsep.join([str(pkg_root)] + sys.path)
    child = _last_json(subprocess.run([sys.executable, str(script)], capture_output=True,
                                      text=True, cwd=str(tmp_path), env=env, timeout=600))
    assert (child["fingerprint"], child["created"]) == (second.fingerprint, False), child
    assert (child["hits"], child["misses"]) == (1, 0), child
    assert (in_process, child["value"]) == (5.0, 5.0)


LOOP_MODULE = ("from kelp.api import ops\n\nSCALE = {scale}\n\n\n"
               "def body(i, carry):\n    return carry + SCALE\n\n\n"
               "def k(x):\n    return ops.fori_loop(0, 3, body, x)\n")


@jit_only
def test_loop_body_value_changed_in_memory_recompiles(pkg_root, generated_folder, tmp_path):
    """The same for a kernel whose value is read inside an ``ops.fori_loop``
    body: the loop's compiled form is dropped with the physics, so the
    second driver computes ``x + 15``, and a fresh process whose module file
    has the new value loads that driver from the cache and computes the same.

    Mutant: the overloads of ``ops`` left out of ``forget_compiled_physics``
    -> red: the second driver links the loop compiled for the first
    (``x + 6``), writes it to the cache under the new name, and the fresh
    process loads it.
    """
    path = _write(pkg_root / "rc_loop_mod.py", LOOP_MODULE.format(scale="2.0"))
    mod = _import("rc_loop_mod")
    first = _driver(mod.k)
    assert _call(first, np.ones(3))[0] == 7.0
    mod.SCALE = 5.0
    second = _driver(mod.k)
    assert second.fingerprint != first.fingerprint and second.created
    in_process = float(_call(second, np.ones(3))[0])

    _write(path, LOOP_MODULE.format(scale="5.0"))
    script = _write(tmp_path / "child.py", CHILD_SCRIPT.format(module="rc_loop_mod"))
    env = _child_env(KELP_GENERATED_DIR=generated_folder,
                     NUMBA_CACHE_DIR=os.path.abspath(numba.config.CACHE_DIR or tmp_path / "numba"))
    env["PYTHONPATH"] = os.pathsep.join([str(pkg_root)] + sys.path)
    child = _last_json(subprocess.run([sys.executable, str(script)], capture_output=True,
                                      text=True, cwd=str(tmp_path), env=env, timeout=600))
    assert (child["fingerprint"], child["created"]) == (second.fingerprint, False), child
    assert (child["hits"], child["misses"]) == (1, 0), child
    assert (in_process, child["value"]) == (16.0, 16.0)


STRIDE_MODULE = ("import numpy as np\n\n"
                 "TABLE = np.array([[0.001, 0.002], [0.003, 0.004]], order={order!r})\n\n\n"
                 "def coefficient():\n    return TABLE.strides[0] * TABLE[0, 0]\n")


def _stride_module(name, module_id, physics):
    """A ``sinker`` whose only kernel is the vertical velocity term ``physics.coefficient``."""
    from tests._module_column import Sinker

    def kernels(self):
        return (KernelSpec("vertical_velocity", physics.coefficient, (), ("dw",)),)

    return type(f"Stride{module_id}", (Sinker,), {
        "name": name, "module_id": module_id, "kernels": kernels,
        "attributes": lambda self, preflight, run: {}})


def test_layout_change_in_memory_recompiles_in_a_run(pkg_root, generated_folder, tmp_path,
                                                     monkeypatch):
    """Two ``kelp run`` calls in one process with a vertical velocity term
    that reads the strides of a global table (``strides[0] * TABLE[0, 0]``):
    the table in C order, then in Fortran order with the same values.  The
    second run builds a driver of another name and moves its particle to the
    depth of a run whose table is in Fortran order from the import (a module
    of its own, compiled afresh in this process), bit for bit.

    Mutant: the strides dropped from the array record -> red: the second run
    reuses the first driver (one file) and keeps the C-order speed.
    """
    import netCDF4 as nc

    from kelp.cli.main import main
    from kelp.engine import registry
    from tests import _column_runs as cr
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    _write(pkg_root / "rc_stride_mod.py", STRIDE_MODULE.format(order="C"))
    _write(pkg_root / "rc_stride_ref_mod.py", STRIDE_MODULE.format(order="F"))
    mod, ref = _import("rc_stride_mod"), _import("rc_stride_ref_mod")
    registry.register_module(_stride_module("stride_sinker", 74, mod))
    registry.register_module(_stride_module("stride_ref", 75, ref))
    mesh, data = cr.zlevel_case(tmp_path / "forcing", n_time=4)

    def depth(name, label):
        cfg = cr.config(tmp_path / label, mesh, data, modules={name: {}}, n_steps=1,
                        seeds=[cr.SEEDS[0]])
        assert main(["run", str(cfg)]) == 0
        with nc.Dataset(cfg.parent / "out.nc") as ds:
            return np.asarray(ds.variables["z"][:], dtype=np.float64)

    z_c = depth("stride_sinker", "c")
    first = sorted(p.name for p in generated_folder.glob("kelp_gen_drv_*.py"))
    mod.TABLE = np.array(mod.TABLE, order="F")
    z_f = depth("stride_sinker", "f")
    drivers = sorted(p.name for p in generated_folder.glob("kelp_gen_drv_*.py"))
    z_ref = depth("stride_ref", "ref")
    assert (mod.coefficient(), ref.coefficient()) == (0.008, 0.008)
    assert np.array_equal(_bits(z_f), _bits(z_ref)), (z_f, z_ref)
    assert not np.array_equal(_bits(z_f), _bits(z_c)), (z_f, z_c)
    assert len(first) == 1 and len(drivers) == 2, (first, drivers)


@jit_only
def test_before_compile_walks_the_template_roots(pkg_root):
    """``before_compile`` walks the template roots it is given: with a root
    unchanged since the build it passes; with a value the root reads
    changed in memory it refuses.

    Mutant: ``roots`` left out of the walk in ``before_compile`` -> red
    (the unchanged root refused: the name is formed without it).
    """
    from kelp.backends.numba import driver_gen

    _write(pkg_root / "rc_root_mod.py", SCALE_MODULE.format(scale="2.0")
           + "\n\nG = 9.0\n\n\ndef helper(x):\n    return x * G\n")
    mod = _import("rc_root_mod")
    driver = _driver(mod.k)
    roots = (mod.helper,)
    functions = (mod.k,)
    name = driver_gen.fingerprint(driver.source, functions, roots=roots)
    assert name != driver.fingerprint
    assert not driver.drive.signatures
    driver_gen.before_compile(driver.drive, (), name, driver.source, functions, roots=roots)
    mod.G = 10.0
    with pytest.raises(ValueError, match=(
            rf"kelp: the physics code of driver kelp_gen_drv_{name} changed in memory after the "
            rf"driver was built \(now kelp_gen_drv_[0-9a-f]{{32}}\); build the driver again\Z")):
        driver_gen.before_compile(driver.drive, (), name, driver.source, functions, roots=roots)


@jit_only
def test_change_between_build_and_first_call_refused(pkg_root):
    """A value changed in memory after the build and before the first call:
    the call is refused (the name would no longer name the code compiled);
    with the value restored the driver runs, and a new build computes the
    new value.

    Mutant: the re-walk before the first call dropped -> red (no refusal).
    """
    _write(pkg_root / "rc_late_mod.py", SCALE_MODULE.format(scale="2.0"))
    mod = _import("rc_late_mod")
    driver = _driver(mod.k)
    mod.SCALE = 5.0
    changed = _driver(mod.k)
    expected = (f"kelp: the physics code of driver kelp_gen_drv_{driver.fingerprint} changed in "
                f"memory after the driver was built (now kelp_gen_drv_{changed.fingerprint}); "
                f"build the driver again")
    with pytest.raises(ValueError, match=re.escape(expected) + r"\Z"):
        _call(driver, np.ones(3))
    assert not driver.drive.signatures
    assert _call(changed, np.ones(3))[0] == 5.0
    mod.SCALE = 2.0
    assert _call(driver, np.ones(3))[0] == 2.0


@jit_only
def test_new_signature_recompiles(pkg_root, monkeypatch):
    """A call that compiles a driver again for new argument types (a
    read-only array) is checked like a first call: with the value its name
    stands for it computes that value, though another driver compiled the
    callee for another value in between; with the value changed it is
    refused.  A call with types already compiled walks nothing.

    Mutant: the check made only before the first call (no compiled
    signature) -> red (5.0: the callee compiled for the other driver).
    """
    _write(pkg_root / "rc_sig_mod.py", SCALE_MODULE.format(scale="2.0"))
    mod = _import("rc_sig_mod")
    readonly = np.ones(3)
    readonly.flags.writeable = False
    readonly_active = np.ones(3, dtype=np.bool_)
    readonly_active.flags.writeable = False
    first = _driver(mod.k)
    assert _call(first, np.ones(3))[0] == 2.0
    mod.SCALE = 5.0
    assert _call(_driver(mod.k), np.ones(3))[0] == 5.0
    mod.SCALE = 2.0
    assert _call(first, readonly)[0] == 2.0
    assert len(first.drive.signatures) == 2
    mod.SCALE = 5.0
    with pytest.raises(ValueError, match="changed in memory after the driver was built"):
        _call(first, np.ones(3), active=readonly_active)
    mod.SCALE = 2.0

    from kelp.backends.numba import driver_gen
    walks = []
    real = driver_gen.walk_for_driver
    monkeypatch.setattr(driver_gen, "walk_for_driver", lambda *a: walks.append(a) or real(*a))
    _call(first, np.ones(3))
    _call(first, readonly)
    assert walks == []


def test_unchanged_rebuild_reuses(pkg_root):
    """Two builds of an unchanged driver in one process share one file and
    give the same bits; a driver of another layout over the same kernel,
    compiled after the reset, gives the same bits too, and so does the first
    driver after it.

    Mutant: ``build`` not reusing the module already imported from the
    same file -> red (another dispatcher).
    """
    _write(pkg_root / "rc_same_mod.py",
           "from kelp.api import ops\n\nSCALE = 1.25\n\n\n"
           "def k(x):\n    return ops.sqrt(x) * SCALE + ops.exp(-x) * ops.sin(x)\n")
    mod = _import("rc_same_mod")
    x = np.random.default_rng(3).uniform(0.0, 10.0, 1000)
    first = _driver(mod.k)
    a = _call(first, x).copy()
    again = _driver(mod.k)
    assert (again.fingerprint, again.created) == (first.fingerprint, False)
    assert again.drive is first.drive
    b = _call(again, x).copy()
    other = _driver(mod.k, particle=("y", "x"))
    assert other.fingerprint != first.fingerprint
    assert not getattr(other.drive, "signatures", ())
    c = _call(other, x, y=np.zeros_like(x)).copy()
    d = _call(first, x).copy()
    ref = np.array([mod.k(v) for v in x])
    for got in (b, c, d):
        assert np.array_equal(_bits(got), _bits(a))
    assert np.array_equal(_bits(a), _bits(ref))


@jit_only
def test_forget_refuses_unknown_numba_layout(pkg_root, monkeypatch):
    """A registered function whose Numba template has no ``_impl_cache``
    (another Numba version) makes the reset refuse, naming the attribute.

    Mutant: a template without the attribute skipped -> red (no error).
    """
    _write(pkg_root / "rc_layout_mod.py", SCALE_MODULE.format(scale="3.0"))
    mod = _import("rc_layout_mod")
    ops_numba.register_physics_modules(("rc_layout_mod",))
    from numba.core.registry import cpu_target
    cpu_target.typing_context.refresh()
    (template,) = cpu_target.typing_context.resolve_value_type(mod.k).templates
    monkeypatch.delattr(template, "_impl_cache")
    expected = (f"kelp: Numba {numba.__version__} keeps compiled physics functions where KELP "
                f"cannot reset them (its templates have no _impl_cache); a driver built after a "
                f"physics module changed in memory could reuse old code. Pin numba to a version "
                f"KELP supports")
    with pytest.raises(RuntimeError, match=re.escape(expected) + r"\Z"):
        ops_numba.forget_compiled_physics()


NO_JIT_SCRIPT = '''\
import json, sys
from numba.core.registry import cpu_target
from kelp.backends.numba import ops_numba
ops_numba.register_physics_modules(("tests._physics_settling", "tests._physics_drag"))


def touched(*args, **kwargs):
    raise RuntimeError("the typing context was touched")


cpu_target.typing_context.refresh = touched
cpu_target.typing_context.resolve_value_type = touched
before = set(sys.modules)
result = ops_numba.forget_compiled_physics()
print(json.dumps(dict(result=repr(result), new=sorted(set(sys.modules) - before))))
'''


def test_forget_without_jit_is_a_no_op(tmp_path):
    """With ``NUMBA_DISABLE_JIT=1`` nothing is compiled: the reset returns
    None, raises nothing, imports nothing and leaves Numba's typing context
    alone.

    Mutant: the early return without the JIT dropped -> red (the typing
    context is refreshed).
    """
    script = _write(tmp_path / "no_jit.py", NO_JIT_SCRIPT)
    env = _child_env(NUMBA_DISABLE_JIT=1, NUMBA_CACHE_DIR=tmp_path / "numba")
    result = _last_json(subprocess.run([sys.executable, str(script)], capture_output=True,
                                       text=True, cwd=str(REPO), env=env, timeout=600))
    assert result == {"result": "None", "new": []}
