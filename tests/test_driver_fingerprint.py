"""The fingerprint of a generated driver: a hash of the code Numba compiles, read from memory.

The name of a generated driver follows the code objects of every function
the kernels reach, the global values that code reads, the fixed overloads
and draws of ``ops_numba`` and the library versions; never the source files
on disk.  Values the walk cannot hash, foreign Numba registrations and
cached helpers outside ``kelp`` are refused.

Every test gets its own folder of generated files through
``KELP_GENERATED_DIR``; kernel modules are written into ``tmp_path`` under
names no other test uses.  Each test names in its docstring the mutant of
the walk that turns it red.
"""
from __future__ import annotations

import importlib
import os
import py_compile
import re
import subprocess
import sys
from pathlib import Path

import llvmlite
import numba
import numpy as np
import pytest

from kelp.api import KernelSpec
from kelp.backends.numba import driver_gen as dg
from kelp.backends.numba.driver_gen import SumDriver, SumLayout, bind_kernel
from tests import _physics_cases as C
from tests._physics_drag import drag_velocity
from tests._physics_settling import settling_velocity

REPO = Path(__file__).resolve().parents[1]
JIT_OFF = bool(numba.config.DISABLE_JIT)


def _fpm():
    """The walk module (imported here, so the tests through ``SumDriver`` also run where it is absent)."""
    return importlib.import_module("kelp.backends.numba.fingerprint")


def _ops_numba():
    return importlib.import_module("kelp.backends.numba.ops_numba")


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def generated_folder(tmp_path_factory, monkeypatch):
    """Every test builds into its own folder."""
    folder = tmp_path_factory.mktemp("generated")
    monkeypatch.setenv("KELP_GENERATED_DIR", str(folder))
    return folder


def _drop_modules(prefixes):
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            del sys.modules[name]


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
    return path


def _import(name: str):
    importlib.invalidate_caches()
    return importlib.import_module(name)


def _bound(fn, inputs=("x",)):
    return bind_kernel(KernelSpec("vertical_velocity", fn, tuple(inputs), ("dw",)), 40)


def _driver(*fns, inputs=("x",)):
    return SumDriver([_bound(fn, inputs) for fn in fns], SumLayout(particle=tuple(inputs)))


def _call(driver, x):
    out = np.empty(x.shape[0])
    return driver(np.ones(x.shape[0], dtype=np.bool_), {"x": x}, out)


def _fp(*fns):
    """The fingerprint of ``fns`` with a fixed source text."""
    return dg.fingerprint("source", list(fns))


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


# ---------------------------------------------------------------------------
# What is in memory, not what is on disk
# ---------------------------------------------------------------------------


def test_constant_in_memory_changes_the_fingerprint(pkg_root, monkeypatch):
    """A module constant changed in memory after the import gives another
    driver name; the kernel file is untouched.

    Mutant: global values not recorded -> red (the name unchanged).
    """
    path = _write(pkg_root / "fp_const_mod.py",
                  "SCALE = 1.5\n\n\ndef k(x):\n    return x * SCALE\n")
    mod = _import("fp_const_mod")
    text = path.read_bytes()
    base = _driver(mod.k).fingerprint
    monkeypatch.setattr(mod, "SCALE", 2.5)
    changed = _driver(mod.k).fingerprint
    assert path.read_bytes() == text
    assert changed != base
    monkeypatch.setattr(mod, "SCALE", 1.5)
    assert _driver(mod.k).fingerprint == base


def test_helper_in_another_module_changes_the_fingerprint(pkg_root, monkeypatch):
    """The kernel calls ``helpers.gravity`` of a sibling module; swapping the
    helper's code in memory gives another driver name.

    Mutant: the walk not following a function reached through a module
    attribute -> red (the name unchanged).
    """
    _write(pkg_root / "fp_help_pkg" / "__init__.py", "")
    _write(pkg_root / "fp_help_pkg" / "helpers.py",
           "G = 9.80665\n\n\ndef gravity(x):\n    return x * G\n\n\n"
           "def other(x):\n    return x * 2.0\n")
    _write(pkg_root / "fp_help_pkg" / "kern.py",
           "from . import helpers\n\n\ndef k(x):\n    return helpers.gravity(x)\n")
    kern = _import("fp_help_pkg.kern")
    helpers = _import("fp_help_pkg.helpers")
    base = _driver(kern.k).fingerprint
    monkeypatch.setattr(helpers.gravity, "__code__", helpers.other.__code__)
    assert _driver(kern.k).fingerprint != base


def test_package_attribute_changes_the_fingerprint(pkg_root, monkeypatch):
    """The kernel reads ``pkg.cfg.G`` (an attribute of a submodule of a
    package): setting it in memory changes the driver name; setting an
    attribute the code never names does not.

    Mutants: module attributes not recorded -> red (the first half); every
    attribute of the module recorded -> red (the second half).
    """
    _write(pkg_root / "fp_attr_pkg" / "__init__.py", "from . import cfg\n")
    _write(pkg_root / "fp_attr_pkg" / "cfg.py", "G = 9.80665\nUNUSED = 1.0\n")
    _write(pkg_root / "fp_attr_kern.py",
           "import fp_attr_pkg\n\n\ndef k(x):\n    return x * fp_attr_pkg.cfg.G\n")
    kern = _import("fp_attr_kern")
    cfg = _import("fp_attr_pkg.cfg")
    base = _driver(kern.k).fingerprint
    monkeypatch.setattr(cfg, "UNUSED", 2.0)
    assert _driver(kern.k).fingerprint == base
    monkeypatch.setattr(cfg, "G", 9.81)
    assert _driver(kern.k).fingerprint != base


def test_disk_edit_after_import_changes_nothing(pkg_root):
    """The kernel file rewritten on disk after the import (another constant
    in the module and in the kernel's body) leaves the driver name; the
    driver built then computes the physics in memory (the Python reference
    before the edit, not after); its file is named by the first fingerprint.

    Mutant: hashing ``inspect.getsource`` (or the file) -> red (the new text
    gives another name).
    """
    path = _write(pkg_root / "fp_disk_mod.py",
                  "SCALE = 2.0\n\n\ndef k(x):\n    return x * SCALE + 0.5\n")
    mod = _import("fp_disk_mod")
    first = _driver(mod.k).fingerprint
    path.write_text("SCALE = 3.0\n\n\ndef k(x):\n    return x * SCALE + 0.25\n")
    stat = path.stat()
    os.utime(path, (stat.st_atime + 10.0, stat.st_mtime + 10.0))
    importlib.invalidate_caches()
    driver = _driver(mod.k)
    assert driver.fingerprint == first
    assert driver.path.name == f"{dg.FILE_PREFIX}{first}.py"
    x = np.linspace(-1.0, 1.0, 33)
    out = _call(driver, x)
    reference = np.array([mod.k(v) for v in x])
    assert _bits(out).tolist() == _bits(reference).tolist()
    assert _bits(out).tolist() == _bits(x * 2.0 + 0.5).tolist()
    assert not np.array_equal(out, x * 3.0 + 0.25)


FINGERPRINT_SCRIPT = '''\
from tests import _physics_cases as C
from kelp.backends.numba.driver_gen import fingerprint, render_sum_driver

kernels, layout = C.three_kernels()
print("FP", fingerprint(render_sum_driver(kernels, layout), [k.spec.function for k in kernels]))
'''


def test_fingerprint_same_in_two_processes(tmp_path):
    """Two interpreters with different string hash seeds give the three-kernel
    driver the name this process gives it.

    Mutants: a set iterated unsorted, or ``id()`` in a record -> red.
    """
    script = _write(tmp_path / "run_fp.py", FINGERPRINT_SCRIPT)
    kernels, layout = C.three_kernels()
    mine = dg.fingerprint(dg.render_sum_driver(kernels, layout),
                          [k.spec.function for k in kernels])
    got = []
    for seed in (1, 2):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path),
               "PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": str(seed),
               "NUMBA_CACHE_DIR": str(tmp_path / f"numba_{seed}"),
               "KELP_GENERATED_DIR": str(tmp_path / f"gen_{seed}")}
        proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                              cwd=str(tmp_path), env=env, timeout=600)
        assert proc.returncode == 0, proc.stderr[-3000:]
        lines = [ln.split()[1] for ln in proc.stdout.splitlines() if ln.startswith("FP ")]
        assert lines, proc.stdout
        got.append(lines[-1])
    assert got == [mine, mine]


def test_moved_lines_keep_the_fingerprint(pkg_root):
    """Two kernel modules that differ only by inserted comment lines (above
    the function and inside its body; two module names, the same function
    text) give equal walks.

    Mutant: ``co_firstlineno`` or the line table recorded -> red.
    """
    body = "SCALE = 1.5\n\n\ndef k(x):\n    y = x * SCALE\n    return y + 1.0\n"
    moved = ("SCALE = 1.5\n# a comment\n# another comment\n\n\ndef k(x):\n"
             "    y = x * SCALE\n    # inside\n\n    return y + 1.0\n")
    _write(pkg_root / "fp_lines_a.py", body)
    _write(pkg_root / "fp_lines_b.py", moved)
    a, b = _import("fp_lines_a"), _import("fp_lines_b")
    assert a.k.__code__.co_firstlineno != b.k.__code__.co_firstlineno
    walk = _fpm().walk
    assert walk([a.k]).digest == walk([b.k]).digest


def test_unhashable_value_refused(pkg_root, generated_folder):
    """A kernel naming a global ``dict``, or an object of a user class, is
    refused naming the kernel, the path and the type; nothing is written.

    Mutant: a ``repr`` fallback for other values -> red (accepted).
    """
    _write(pkg_root / "fp_bad_values.py",
           "TABLE = {'a': 1.0}\n\n\nclass Settings:\n    g = 9.8\n\n\nSETTINGS = Settings()\n\n\n"
           "def k_dict(x):\n    return x * TABLE['a']\n\n\n"
           "def k_object(x):\n    return x * SETTINGS.g\n")
    mod = _import("fp_bad_values")
    for fn, path, kind in ((mod.k_dict, "global 'TABLE'", "dict"),
                           (mod.k_object, "global 'SETTINGS'", "fp_bad_values.Settings")):
        with pytest.raises(ValueError, match=(
                rf"kelp: the compiled code of kernel fp_bad_values\.{fn.__name__} reaches "
                rf"{path} = {kind}, a value the generated driver cannot fingerprint; valid: "
                r"numbers, strings")):
            _driver(fn)
    assert list(generated_folder.iterdir()) == []


def test_numba_dispatcher_refused(pkg_root, generated_folder):
    """A Numba dispatcher of a physics module that a kernel calls (by its
    imported name, or as an attribute of its module through a helper), with
    ``cache=True`` or without, is refused before any file is written, with
    the message naming the kernel and the dispatcher; one only Python-side
    code names is accepted; the core draws (``_philox_uint64``, reached
    through the overloads) are accepted.

    Mutants: the rule dropped -> red (a driver written); the rule only for
    dispatchers with ``cache=True`` -> red (the plain ``njit`` helper
    accepted); the rule applied to ``kelp.`` modules -> red (every driver
    refused, the drag kernel's too).
    """
    _write(pkg_root / "fp_jit_pkg" / "__init__.py", "")
    _write(pkg_root / "fp_jit_pkg" / "helpers.py",
           "from numba import njit\n\nC = 2.0\n\n\n@njit(cache=True)\ndef scale(x):\n    return x * C\n"
           "\n\n@njit\ndef plain(x):\n    return x * C\n")
    _write(pkg_root / "fp_jit_pkg" / "kern.py",
           "from .helpers import scale\n\n\ndef k(x):\n    return scale(x)\n")
    _write(pkg_root / "fp_jit_pkg" / "attr.py",
           "from . import helpers\n\n\ndef _h(x):\n    return helpers.scale(x)\n\n\n"
           "def k(x):\n    return _h(x)\n")
    _write(pkg_root / "fp_jit_pkg" / "uncached.py",
           "from .helpers import plain\n\n\ndef k(x):\n    return plain(x)\n")
    _write(pkg_root / "fp_jit_pkg" / "setup.py",
           "from numba import njit\n\nC = 2.0\n\n\n@njit(cache=True)\ndef prepare_table():\n"
           "    return 42\n\n\ndef k(x):\n    return x * C\n")
    kern, attr, uncached, setup = (_import(f"fp_jit_pkg.{n}")
                                   for n in ("kern", "attr", "uncached", "setup"))
    assert SumDriver(*C.three_kernels()).created   # the drag kernel draws: the core hash is reached
    if JIT_OFF:  # njit returns the plain function: nothing to refuse
        assert _driver(kern.k).created
        return
    before = sorted(generated_folder.iterdir())
    for fn, helper in ((kern.k, "scale"), (attr.k, "scale"), (uncached.k, "plain")):
        with pytest.raises(ValueError, match=(
                rf"kelp: the kernel {re.escape(fn.__module__)}\.k reaches "
                rf"fp_jit_pkg\.helpers\.{helper}, a Numba dispatcher defined outside kelp; "
                r"physics modules are written with kelp\.api\.ops only \(no Numba in physics "
                r"code\): write it as a plain function")):
            _driver(fn)
    assert sorted(generated_folder.iterdir()) == before
    out = _call(_driver(setup.k), np.ones(3))
    assert out.tolist() == [2.0, 2.0, 2.0]


def _typing_of_another_sqrt(x):
    def impl(x):
        return x
    return impl


def test_fixed_roots_enter_the_fingerprint(monkeypatch):
    """The constant and the core hash the draw overloads read, and the
    typing function of ``ops.sqrt`` in ``_OVERLOADS``, each change the driver
    name of a kernel that draws (or takes a square root).

    Mutant: the fixed roots left out of the walk -> red.
    """
    ops_numba = _ops_numba()
    drag = _fp(drag_velocity)
    settling = _fp(settling_velocity)
    with monkeypatch.context() as mp:
        mp.setattr(ops_numba, "_INV_2_53", ops_numba._INV_2_53 * 2.0)
        assert _fp(drag_velocity) != drag
    with monkeypatch.context() as mp:
        # another compiled function of the core (one outside ``kelp.`` is refused)
        mp.setattr(ops_numba, "_philox_uint64", ops_numba._uint64_to_two_uniforms)
        assert _fp(drag_velocity) != drag
    with monkeypatch.context() as mp:
        mp.setitem(ops_numba._OVERLOADS, "sqrt", _typing_of_another_sqrt)
        assert _fp(settling_velocity) != settling
    assert (_fp(drag_velocity), _fp(settling_velocity)) == (drag, settling)


def test_versions_enter_the_fingerprint(monkeypatch):
    """Numba's, llvmlite's, NumPy's and Python's versions and Python's cache tag
    each change the name.

    Mutant: one of them left out -> red.
    """
    base = _fp(settling_velocity)
    for module, attr in ((numba, "__version__"), (llvmlite, "__version__"),
                         (np, "__version__"), (sys, "version"),
                         (sys.implementation, "cache_tag")):
        with monkeypatch.context() as mp:
            mp.setattr(module, attr, getattr(module, attr) + ".post1")
            assert _fp(settling_velocity) != base, (getattr(module, "__name__", module), attr)
    assert _fp(settling_velocity) == base


def test_walk_stays_out_of_stop_packages(monkeypatch):
    """The walk of the drag kernel and the fixed roots records no function of
    NumPy, Numba, llvmlite or the standard library, and fewer than 200
    functions.

    Mutant: walking into ``numpy`` -> red.
    """
    fpm = _fpm()
    ops_numba = _ops_numba()
    seen = []
    real = fpm._Walker._walk_function

    def spy(self, fn, path):
        seen.append(fn.__module__)
        return real(self, fn, path)

    monkeypatch.setattr(fpm._Walker, "_walk_function", spy)
    result = fpm.walk([drag_velocity], roots=ops_numba.fingerprint_roots(),
                      code_only=ops_numba.fingerprint_code_roots())

    def stopped(module):
        top = module.partition(".")[0]
        return top in ("numpy", "numba", "llvmlite") or top in sys.stdlib_module_names

    assert seen and not [m for m in seen if stopped(m)], sorted(set(seen))
    assert "tests._physics_drag" in seen and "kelp.backends.numba.ops_numba" in seen
    assert result.n_functions < 200, result.n_functions


def test_closure_from_the_walk(pkg_root):
    """The closure of a kernel that calls a helper of another module through a
    module attribute holds both modules and not a module the kernel module
    imports but never names; that kernel's driver compiles and equals the
    Python reference.

    Mutant: the closure from the import statements -> red (the unused module
    listed).
    """
    _write(pkg_root / "fp_clo_pkg" / "__init__.py", "")
    _write(pkg_root / "fp_clo_pkg" / "helpers.py",
           "G = 9.80665\n\n\ndef gravity(x):\n    return x * G\n")
    _write(pkg_root / "fp_clo_pkg" / "unused.py", "def never(x):\n    return x\n")
    _write(pkg_root / "fp_clo_pkg" / "kern.py",
           "from . import helpers\nfrom . import unused\n\n\n"
           "def k(x):\n    return helpers.gravity(x) + 1.0\n")
    kern = _import("fp_clo_pkg.kern")
    assert dg.kernel_closure([kern.k]) == ("fp_clo_pkg.helpers", "fp_clo_pkg.kern")
    driver = _driver(kern.k)
    assert driver.closure == ("fp_clo_pkg.helpers", "fp_clo_pkg.kern")
    x = np.linspace(-3.0, 3.0, 41)
    assert _bits(_call(driver, x)).tolist() == _bits([kern.k(v) for v in x]).tolist()


def test_numpy_and_bool_values_differ(pkg_root, monkeypatch):
    """Module constants ``True``, ``1``, ``np.bool_(True)``, ``np.int32(1)``,
    ``np.float64(1.0)``, ``1.0``, ``-0.0`` and ``0.0`` give eight names.

    Mutants: ``bool`` recorded as ``int``, or NumPy scalars through
    ``float()`` -> red.
    """
    _write(pkg_root / "fp_value_mod.py", "C = 1.0\n\n\ndef k(x):\n    return x * C\n")
    mod = _import("fp_value_mod")
    names = []
    for value in (True, 1, np.bool_(True), np.int32(1), np.float64(1.0), 1.0, -0.0, 0.0):
        monkeypatch.setattr(mod, "C", value)
        names.append(_fp(mod.k))
    assert len(set(names)) == 8, names


def test_array_values_enter_the_fingerprint(pkg_root, monkeypatch):
    """A kernel reading a float64 array global: one element changed, the
    shape changed with the same flat bytes, and the dtype changed with the
    same values each give another name; a non-contiguous slice and its
    contiguous copy give two names (Numba compiles another layout for each),
    another slice of the first shape and strides a third.

    Mutants: the array recorded without its dtype, shape and bytes -> red;
    the strides dropped -> red (the slice and its copy one name).
    """
    _write(pkg_root / "fp_array_mod.py",
           "import numpy as np\n\nTABLE = np.zeros(1)\n\n\n"
           "def k(x):\n    return x * TABLE.sum()\n")
    mod = _import("fp_array_mod")
    base = np.array([[1.0, 2.0], [3.0, 4.0]])
    names = {}
    for label, value in (("base", base),
                         ("element", np.array([[1.0, 2.0], [3.0, 4.5]])),
                         ("shape", base.reshape(4)),
                         ("dtype", base.astype(np.float32))):
        monkeypatch.setattr(mod, "TABLE", value)
        names[label] = _fp(mod.k)
    assert len(set(names.values())) == 4, names
    row = np.arange(8.0)
    monkeypatch.setattr(mod, "TABLE", row[::2])
    strided = _fp(mod.k)
    monkeypatch.setattr(mod, "TABLE", np.ascontiguousarray(row[::2]))
    copied = _fp(mod.k)
    monkeypatch.setattr(mod, "TABLE", row[1::2])
    assert len({strided, copied, _fp(mod.k)}) == 3


def test_array_layout_enters_the_fingerprint(pkg_root, monkeypatch):
    """A 2-D float64 array global in C order and in Fortran order with the
    same values gives two names: a kernel may read the layout (its strides),
    and Numba compiles each layout on its own; the same layout again gives
    the same name.

    Mutant: the strides dropped from the array record -> red (one name).
    """
    _write(pkg_root / "fp_layout_mod.py",
           "import numpy as np\n\nTABLE = np.zeros((2, 2))\n\n\n"
           "def k(x):\n    return x * TABLE[0, 1]\n")
    mod = _import("fp_layout_mod")
    values = np.array([[1.0, 2.0], [3.0, 4.0]])
    names = []
    for order in ("C", "F", "C"):
        monkeypatch.setattr(mod, "TABLE", np.array(values, order=order))
        names.append(_fp(mod.k))
    assert names[0] != names[1] and names[0] == names[2], names


def test_structured_values_refused(pkg_root):
    """A kernel reading a structured array global, or a ``np.void`` record of
    one, is refused with the value message (structured dtypes named among the
    refused kinds): the bytes of a structured value do not say which field
    is which.

    Mutant: the structured test dropped -> red (both accepted).
    """
    _write(pkg_root / "fp_struct_mod.py",
           "import numpy as np\n\n"
           "TABLE = np.array([(1.0, 2.0)], dtype=[('a', 'f8'), ('b', 'f8')])\n"
           "REC = TABLE[0]\n\n\n"
           "def k_arr(x):\n    return x * TABLE['a'][0]\n\n\n"
           "def k_void(x):\n    return x * REC['a']\n")
    mod = _import("fp_struct_mod")
    assert isinstance(mod.REC, np.void)
    for fn, path, kind in ((mod.k_arr, "global 'TABLE'", r"numpy\.ndarray"),
                           (mod.k_void, "global 'REC'", r"numpy\.void")):
        with pytest.raises(ValueError, match=(
                rf"kelp: the compiled code of kernel fp_struct_mod\.{fn.__name__} reaches "
                rf"{path} = {kind}, a value the generated driver cannot fingerprint; valid: .*"
                r"NumPy scalars and arrays \(no object or structured dtype\)")):
            _fp(fn)


def test_closure_cell_enters_the_fingerprint(pkg_root, monkeypatch):
    """A kernel calling a top-level helper made by a factory (a closure over
    a value): the helper made again with another value changes the name.

    Mutant: the closure cells left out of the walk -> red.
    """
    _write(pkg_root / "fp_factory_mod.py",
           "def _make(c):\n    def h(x):\n        return x * c\n    return h\n\n\n"
           "h = _make(2.0)\n\n\ndef k(x):\n    return h(x)\n")
    mod = _import("fp_factory_mod")
    base = _fp(mod.k)
    monkeypatch.setattr(mod, "h", mod._make(2.0))
    assert _fp(mod.k) == base
    monkeypatch.setattr(mod, "h", mod._make(3.0))
    assert _fp(mod.k) != base


def test_ops_module_attributes_not_followed(pkg_root, monkeypatch):
    """A kernel that calls ``ops.sqrt`` and reads an attribute named
    ``Callable`` of a helper module is accepted (the name ``Callable`` is not
    looked up in ``kelp.api.ops``, whose functions are recorded by name), and
    the name still changes with that attribute's value.

    Mutant: the walk following the attributes of ``kelp.api.ops`` -> red
    (``ops.Callable``, a typing object, refused).
    """
    _write(pkg_root / "fp_opsattr_helpers.py", "Callable = 2.0\n")
    _write(pkg_root / "fp_opsattr_kern.py",
           "from kelp.api import ops\n\nimport fp_opsattr_helpers\n\n\n"
           "def k(x):\n    return ops.sqrt(x) * fp_opsattr_helpers.Callable\n")
    kern = _import("fp_opsattr_kern")
    helpers = _import("fp_opsattr_helpers")
    base = _fp(kern.k)
    monkeypatch.setattr(helpers, "Callable", 3.0)
    assert _fp(kern.k) != base


def test_fixed_roots_walk_and_keep_the_name(pkg_root):
    """The fixed roots walk without a refusal (the typing functions fully,
    ``_overload`` and ``register_physics_modules`` as code records), and the
    three-kernel name is the same before and after another physics module is
    registered in this process.

    Mutants: ``_overload`` and ``register_physics_modules`` walked fully ->
    red (their ``list`` and ``dict`` globals refused); the registries hashed
    as values -> red (the name changes as ``_REGISTERED`` grows).
    """
    fpm, ops_numba = _fpm(), _ops_numba()
    walked = fpm.walk((), roots=ops_numba.fingerprint_roots(),
                      code_only=ops_numba.fingerprint_code_roots())
    assert walked.n_functions > len(ops_numba.fingerprint_roots())
    assert walked.closure == ()
    kernels, layout = C.three_kernels()
    functions = [k.spec.function for k in kernels]
    source = dg.render_sum_driver(kernels, layout)
    before = dg.fingerprint(source, functions)
    _write(pkg_root / "fp_new_physics.py", "def extra(x):\n    return x + 1.0\n")
    _import("fp_new_physics")
    n = len(ops_numba._REGISTERED)
    ops_numba.register_physics_modules(("fp_new_physics",))
    assert len(ops_numba._REGISTERED) == n + 1
    assert dg.fingerprint(source, functions) == before


def test_two_attributes_of_one_module(pkg_root, monkeypatch):
    """Kernel ``k1`` reads ``helpers.f`` and kernel ``k2`` (walked after it)
    reads ``helpers.g``: swapping the code of ``helpers.g`` in memory changes
    the name.  Two levels: ``k1`` reads ``pkg.sub.f``, ``k2`` reads
    ``pkg.sub.g``: swapping the code of ``pkg.sub.g`` changes the name.

    Mutants: the memo per whole module -> red (``helpers.g`` never walked);
    the memo applied to the module-valued attribute ``(pkg, "sub")`` -> red
    (``pkg.sub.g`` never walked).
    """
    _write(pkg_root / "fp_two_pkg" / "__init__.py", "")
    _write(pkg_root / "fp_two_pkg" / "helpers.py",
           "def f(x):\n    return x + 1.0\n\n\ndef g(x):\n    return x + 2.0\n\n\n"
           "def other(x):\n    return x * 4.0\n")
    _write(pkg_root / "fp_two_pkg" / "a.py",
           "from . import helpers\n\n\ndef k1(x):\n    return helpers.f(x)\n")
    _write(pkg_root / "fp_two_pkg" / "b.py",
           "from . import helpers\n\n\ndef k2(x):\n    return helpers.g(x)\n")
    a, b = _import("fp_two_pkg.a"), _import("fp_two_pkg.b")
    helpers = _import("fp_two_pkg.helpers")
    base = _fp(a.k1, b.k2)
    with monkeypatch.context() as mp:
        mp.setattr(helpers.g, "__code__", helpers.other.__code__)
        assert _fp(a.k1, b.k2) != base

    _write(pkg_root / "fp_deep_pkg" / "__init__.py", "from . import sub\n")
    _write(pkg_root / "fp_deep_pkg" / "sub.py",
           "def f(x):\n    return x + 1.0\n\n\ndef g(x):\n    return x + 2.0\n\n\n"
           "def other(x):\n    return x * 4.0\n")
    _write(pkg_root / "fp_deep_kern.py",
           "import fp_deep_pkg\n\n\ndef k1(x):\n    return fp_deep_pkg.sub.f(x)\n\n\n"
           "def k2(x):\n    return fp_deep_pkg.sub.g(x)\n")
    kern = _import("fp_deep_kern")
    sub = _import("fp_deep_pkg.sub")
    base = _fp(kern.k1, kern.k2)
    with monkeypatch.context() as mp:
        mp.setattr(sub.g, "__code__", sub.other.__code__)
        assert _fp(kern.k1, kern.k2) != base
    assert _fp(kern.k1, kern.k2) == base


def test_foreign_numba_registration_refused(pkg_root, generated_folder):
    """A helper with a Numba ``overload`` of its own, made just before the
    build, and a helper with a ``register_jitable`` of its own are refused
    with the message naming the kernel and the helper; a kernel without one,
    built twice in this process (the second walk meets the registration of
    the first build), is accepted both times; an overload of its helper made
    after those builds (the helper registered by the first) makes the next
    build refuse.

    Mutants: the check dropped -> red; the check without the test of
    ``_REGISTERED`` -> red (the second build); no ``typing_context.refresh()``
    -> red (the overload made just before the walk not seen); the check
    without the test of one template -> red (the late overload accepted).
    """
    from numba.extending import overload

    _write(pkg_root / "fp_foreign_ol.py",
           "def helper(x):\n    return x + 1.0\n\n\ndef k(x):\n    return helper(x)\n")
    _write(pkg_root / "fp_foreign_rj.py",
           "from numba.extending import register_jitable\n\n\n@register_jitable\n"
           "def helper(x):\n    return x + 1.0\n\n\ndef k(x):\n    return helper(x)\n")
    _write(pkg_root / "fp_foreign_clean.py",
           "def helper(x):\n    return x + 1.0\n\n\ndef k(x):\n    return helper(x) * 2.0\n")
    ol, rj, clean = (_import(n) for n in ("fp_foreign_ol", "fp_foreign_rj", "fp_foreign_clean"))

    @overload(ol.helper)
    def _own(x):
        def impl(x):
            return x - 1.0
        return impl

    for mod in (ol, rj):
        name = mod.__name__
        with pytest.raises(ValueError, match=(
                rf"kelp: the kernel {name}\.k reaches {name}\.helper, which has a Numba overload "
                r"or jitable registration of its own; physics modules are written with "
                r"kelp\.api\.ops only \(no Numba in physics code\)")):
            _driver(mod.k)
    assert list(generated_folder.iterdir()) == []
    first = _driver(clean.k)
    x = np.linspace(0.0, 1.0, 5)
    assert _bits(_call(first, x)).tolist() == _bits((x + 1.0) * 2.0).tolist()
    second = _driver(clean.k)
    assert second.fingerprint == first.fingerprint and not second.created

    @overload(clean.helper)
    def _late(x):
        def impl(x):
            return x - 1.0
        return impl

    with pytest.raises(ValueError, match=(
            r"kelp: the kernel fp_foreign_clean\.k reaches fp_foreign_clean\.helper, which has a "
            r"Numba overload or jitable registration of its own")):
        _driver(clean.k)


def test_named_tuple_and_object_arrays_refused(pkg_root):
    """A kernel naming a global ``NamedTuple`` instance, one naming an object
    array and one naming a structured array with an object field are each
    refused with the value message naming the path.

    Mutants: ``isinstance(val, tuple)`` -> red (the ``NamedTuple`` accepted);
    ``arr.dtype == object`` -> red (the structured array accepted).
    """
    _write(pkg_root / "fp_tuple_mod.py",
           "from typing import NamedTuple\n\nimport numpy as np\n\n\n"
           "class Pair(NamedTuple):\n    a: float\n    b: float\n\n\n"
           "PAIR = Pair(1.0, 2.0)\nOBJ = np.array([1.0, None], dtype=object)\n"
           "REC = np.zeros(2, dtype=[('a', 'f8'), ('b', 'O')])\n\n\n"
           "def k_pair(x):\n    return x * PAIR.a\n\n\n"
           "def k_obj(x):\n    return x * OBJ[0]\n\n\n"
           "def k_rec(x):\n    return x * REC['a'][0]\n")
    mod = _import("fp_tuple_mod")
    for fn, path, kind in ((mod.k_pair, "global 'PAIR'", r"fp_tuple_mod\.Pair"),
                           (mod.k_obj, "global 'OBJ'", r"numpy\.ndarray"),
                           (mod.k_rec, "global 'REC'", r"numpy\.ndarray")):
        with pytest.raises(ValueError, match=(
                rf"kelp: the compiled code of kernel fp_tuple_mod\.{fn.__name__} reaches "
                rf"{path} = {kind}, a value the generated driver cannot fingerprint")):
            _fp(fn)


def test_bytecode_only_module_accepted(tmp_path, monkeypatch, generated_folder):
    """A kernel module imported from a ``.pyc`` alone (no ``.py``) builds and
    computes: its code in memory is what is hashed.

    Mutant: a fingerprint that reads the module's source file -> red
    (refused or failing to read it).
    """
    src = _write(tmp_path / "src" / "fp_sourceless_kernel.py",
                 "SCALE = 3.0\n\n\ndef k(x):\n    return x * SCALE\n")
    pyc_dir = tmp_path / "pyc"
    pyc_dir.mkdir()
    py_compile.compile(str(src), cfile=str(pyc_dir / "fp_sourceless_kernel.pyc"), doraise=True)
    monkeypatch.syspath_prepend(str(pyc_dir))
    try:
        mod = _import("fp_sourceless_kernel")
        assert mod.__spec__.origin.endswith(".pyc")
        driver = _driver(mod.k)
        assert driver.created and driver.closure == ("fp_sourceless_kernel",)
        x = np.linspace(-1.0, 1.0, 9)
        assert _bits(_call(driver, x)).tolist() == _bits(x * 3.0).tolist()
    finally:
        _drop_modules(["fp_sourceless_kernel"])

