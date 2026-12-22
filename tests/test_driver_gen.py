"""The generated drivers of module kernels (``kelp.backends.numba.driver_gen``).

Binding a kernel, the rendered source, the import closure and the
fingerprint, the folder and the atomic create-if-absent, the explicit
cleanup, the compiled identity (generated = hand-written = Python reference,
JIT = no-JIT bytes, 1 thread = 4 threads), and the cache across processes
(a hit on reuse, a new driver after a physics edit, the concurrent first
start).

Every test gets its own folder of generated files through
``KELP_GENERATED_DIR``; at teardown no generated source may exist in the
repository (outside ``.tmp/`` and ``.git/``) or in
``$NUMBA_CACHE_DIR/kelp_generated``.  Subprocesses that test the Numba cache
itself get their own ``NUMBA_CACHE_DIR`` folders under ``tmp_path``; the
others inherit this process's folder and are waited for.

Each test names in its docstring the mutant of the generator that turns it
red.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import json
import math
import os
import py_compile
import stat
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numba
import numpy as np
import pytest
from numba import njit, prange
from numba.core.registry import CPUDispatcher

from kelp.api import KernelSpec
from kelp.backends.numba import driver_gen as dg
from kelp.backends.numba import ops_numba
from kelp.backends.numba.driver_gen import (FILE_PREFIX, FIXED_DEPENDENCIES, SumDriver, SumLayout,
                                            bind_kernel, build, clean_generated, fingerprint,
                                            generated_dir, hashed_modules, kernel_closure,
                                            render_sum_driver)
from tests import _physics_cases as C
from tests._physics_drag import drag_velocity
from tests._physics_settling import settling_velocity

REPO = Path(__file__).resolve().parents[1]
JIT_OFF = bool(numba.config.DISABLE_JIT)
jit_only = pytest.mark.skipif(JIT_OFF, reason="tests the compiled code (NUMBA_DISABLE_JIT=1)")

DAY = 86400.0
LAYOUT_1 = SumLayout(particle=("d_eq", "rho_p", "rho_w", "nu_w"))


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _leaked_sources(numba_dir: str):
    """Generated sources outside the temporary folders: in the repository
    (``.tmp/`` and ``.git/`` excluded) and in ``<numba_dir>/kelp_generated``."""
    found = []
    if numba_dir:
        found += sorted((Path(numba_dir) / "kelp_generated").glob(f"{FILE_PREFIX}*.py"))
    for root, dirs, files in os.walk(REPO):
        if Path(root) == REPO:
            dirs[:] = [d for d in dirs if d not in (".tmp", ".git")]
        found += [Path(root) / f for f in files if f.startswith(FILE_PREFIX) and f.endswith(".py")]
    return found


@pytest.fixture(autouse=True)
def generated_folder(tmp_path_factory, monkeypatch):
    """Every test builds into its own folder; no generated source leaks."""
    numba_dir = os.environ.get("NUMBA_CACHE_DIR", "")
    folder = tmp_path_factory.mktemp("generated")
    monkeypatch.setenv("KELP_GENERATED_DIR", str(folder))
    yield folder
    leaked = _leaked_sources(numba_dir)
    assert not leaked, f"generated sources outside the test folders: {leaked}"


@pytest.fixture(scope="module")
def three(tmp_path_factory):
    """The three-kernel driver, built once per module in its own folder."""
    folder = tmp_path_factory.mktemp("generated_three")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(folder))
        kernels, layout = C.three_kernels()
        driver = SumDriver(kernels, layout)
    assert driver.path.parent == folder.resolve()
    return driver


@pytest.fixture(scope="module")
def one(tmp_path_factory):
    """A one-kernel driver (settling only: no seed), built once per module."""
    folder = tmp_path_factory.mktemp("generated_one")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(folder))
        driver = SumDriver([_settling_kernel()], LAYOUT_1)
    return driver


def _settling_kernel(module_id=40):
    return bind_kernel(KernelSpec("vertical_velocity", settling_velocity,
                                  ("d_eq", "rho_p", "rho_w", "nu_w"), ("dw",)), module_id)


def _run(driver, data, *, pid_offset=1000, seeds=C.SEEDS):
    out = np.empty(data["d_eq"].shape[0])
    return driver(data["active"], C.particle_arrays(data), out, pid_offset=pid_offset,
                  scalars=C.SCALARS, seeds=seeds)


def _bits(a):
    return np.ascontiguousarray(a, dtype=np.float64).view(np.uint64)


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _settling_source():
    kernels = [_settling_kernel()]
    closure = kernel_closure([settling_velocity])
    return render_sum_driver(kernels, LAYOUT_1), closure


def _child_env(**extra):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONDONTWRITEBYTECODE": "1"}
    env.update({k: str(v) for k, v in extra.items()})
    return env


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _drop_modules(prefixes):
    for name in list(sys.modules):
        if any(name == p or name.startswith(p + ".") for p in prefixes):
            del sys.modules[name]


PHYSPKG = {
    "__init__.py": "from .consts import CONST\n",
    "consts.py": "CONST = 2.0\n",
    "a.py": ("import math\n"
             "import numpy\n"
             "from kelp.api import ops\n"
             "from . import b\n"
             "from physpkg import CONST\n"
             "\n"
             "SCALE = 1.5\n"
             "\n"
             "\n"
             "def f(x):\n"
             "    from .c import helper\n"
             "    return x\n"
             "\n"
             "\n"
             "def g(x):\n"
             "    from not_installed_pkg import thing\n"
             "    return x\n"),
    "b.py": "import physpkg.d\n\nB = 1\n",
    "c.py": "def helper(x):\n    return x\n",
    "d.py": "D = 1\n",
    "e.py": "E = 1\n",
}


@pytest.fixture
def pkg_root(tmp_path, monkeypatch):
    """A package ``physpkg`` and a top-level module ``solo`` on ``sys.path``."""
    root = tmp_path / "pkgroot"
    for name, text in PHYSPKG.items():
        _write(root / "physpkg" / name, text)
    _write(root / "solo.py", "import math\nfrom kelp.api import ops\n\n\ndef k(x):\n    return x\n")
    monkeypatch.syspath_prepend(str(root))
    importlib.invalidate_caches()
    _drop_modules(["physpkg", "solo"])
    yield root
    _drop_modules(["physpkg", "solo"])


# ---------------------------------------------------------------------------
# Binding a kernel
# ---------------------------------------------------------------------------


def _plain(a, b):
    return a + b


def _with_default(a, b=1.0):
    return a + b


def _star(a, *rest):
    return a


def _kwonly(a, *, b):
    return a + b


def _kwargs(a, **rest):
    return a


def _keyword_name():
    fn = types.FunctionType(_plain.__code__, globals(), "class")
    fn.__qualname__ = "class"
    return fn


_ODD_MODULES = ("ocean-buoyancy", "unique_buoyancy_\u212a")


def _module_named(name):
    module = types.ModuleType(name)
    exec("def k(a, b):\n    return a + b\n", module.__dict__)
    module.k.__module__ = name
    sys.modules[name] = module
    return module.k


def _bad_module_name():
    return _module_named("ocean-buoyancy")


def _normalized_module_name():
    # U+212A KELVIN SIGN is an identifier character that the parser normalizes to K
    return _module_named("unique_buoyancy_\u212a")


def _no_module():
    fn = types.FunctionType(_plain.__code__, {}, "k")  # empty globals: __module__ is None
    fn.__qualname__ = "k"
    return fn


def _shadowed(a):
    return a


_SHADOW_ALIAS = _shadowed


def _shadowed(a):  # noqa: F811  (the module attribute now names another function)
    return -a


_LAMBDA = lambda a, b: a + b  # noqa: E731


class _Holder:
    def method(self, a):
        return a


def _nested():
    def inner(a, b):
        return a + b
    return inner


def _main_function():
    main = types.ModuleType("__main__")
    exec("def main_kernel(a, b):\n    return a + b\n", main.__dict__)
    return main.main_kernel


BIND_CASES = {
    "lambda": (lambda: _LAMBDA, 2, 40, "not a lambda"),
    "nested": (_nested, 2, 40, "nested function or a method"),
    "method": (lambda: _Holder.method, 2, 40, "nested function or a method"),
    "main": (_main_function, 2, 40, "not in __main__"),
    "dispatcher": (lambda: CPUDispatcher(_plain), 2, 40, "plain Python function"),
    "partial": (lambda: functools.partial(_plain), 2, 40, "plain Python function"),
    "builtin": (lambda: math.hypot, 2, 40, "plain Python function"),
    "alias": (lambda: _SHADOW_ALIAS, 1, 40, "attribute '_shadowed'"),
    "default": (lambda: _with_default, 2, 40, "default value"),
    "star_args": (lambda: _star, 2, 40, r"\*rest is not allowed"),
    "keyword_only": (lambda: _kwonly, 2, 40, "keyword-only parameter 'b'"),
    "var_keyword": (lambda: _kwargs, 1, 40, r"\*\*rest is not allowed"),
    "module_name": (_bad_module_name, 2, 40, "'ocean-buoyancy' is not a dotted Python name"),
    "function_name": (_keyword_name, 2, 40, "the function name 'class' is not a Python name"),
    "normalized_module_name": (_normalized_module_name, 2, 40, "is not a dotted Python name"),
    "no_module": (_no_module, 2, 40, "the module name None is not a dotted Python name"),
    "arity": (lambda: _plain, 3, 40, "one input per parameter"),
    "id_31": (lambda: _plain, 2, 31, r"outside \[32, 65536\)"),
    "id_2_16": (lambda: _plain, 2, 2 ** 16, r"outside \[32, 65536\)"),
    "id_bool": (lambda: _plain, 2, True, "module_id must be an integer"),
    "id_float": (lambda: _plain, 2, 40.0, "module_id must be an integer"),
}


@pytest.mark.parametrize("case", list(BIND_CASES))
def test_bind_refusals(case):
    """Each kernel that generated source cannot name by its module and name,
    or call positionally, and each bad module id is refused with a
    ``ValueError`` naming the kernel and the rule.

    Mutant: the ``__qualname__`` check removed -> the nested function and the
    method are accepted (red); the ``bool`` check removed -> ``True`` accepted.
    """
    make, n_inputs, module_id, rule = BIND_CASES[case]
    fn = make()
    spec = KernelSpec("vertical_velocity", fn, tuple(f"x{j}" for j in range(n_inputs)), ("dw",))
    try:
        with pytest.raises(ValueError, match=rule) as info:
            bind_kernel(spec, module_id)
    finally:
        for odd in _ODD_MODULES:
            sys.modules.pop(odd, None)
    if case != "partial":
        assert f"kernel {fn.__module__}.{fn.__qualname__}:" in str(info.value)


def test_bind_accepts_a_plain_kernel():
    """A plain top-level kernel with an integer id in range is bound."""
    bound = bind_kernel(KernelSpec("vertical_velocity", _plain, ("x", "y"), ("dw",)),
                        np.int64(65535))
    assert bound.module_id == 65535 and type(bound.module_id) is int


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def test_render_refusals():
    """An unknown input (the message lists the valid names), a kernel with two
    outputs, no kernel, and a layout name that is a per-call scalar are
    refused.

    Mutant: the vocabulary check of ``render_call`` removed -> the unknown
    input raises ``KeyError`` (red); the reserved-name check of the layout
    removed -> the layout ``g`` accepted (red).
    """
    unknown = bind_kernel(KernelSpec("vertical_velocity", settling_velocity,
                                     ("d_eq", "rho_p", "rho_w", "bogus"), ("dw",)), 40)
    with pytest.raises(ValueError, match=r"settling_velocity: unknown input 'bogus'; valid: "
                                         r"d_eq, rho_p, rho_w, nu_w, t, dt, time_dir, g, real_id, "
                                         r"dt_sub, sub_step, seed, module_id, pid"):
        render_sum_driver([unknown], LAYOUT_1)
    two = bind_kernel(KernelSpec("vertical_velocity", settling_velocity,
                                 ("d_eq", "rho_p", "rho_w", "nu_w"), ("dw", "dz")), 40)
    with pytest.raises(ValueError, match="exactly one output"):
        render_sum_driver([two], LAYOUT_1)
    with pytest.raises(ValueError, match="no module kernel"):
        render_sum_driver([], LAYOUT_1)
    with pytest.raises(ValueError, match="particle array name 'g' is a per-call"):
        render_sum_driver([_settling_kernel()], SumLayout(particle=("d_eq", "rho_p", "g")))


EXPECTED_THREE = '''\
# Generated by kelp.backends.numba.driver_gen; do not edit.
import numpy as np
from numba import njit, prange
from kelp.backends.numba import ops_numba as _ops_numba
import tests._physics_settling as _m0
import tests._physics_drag as _m1
_ops_numba.register_physics_modules(("tests._physics_drag", "tests._physics_settling"))
_k0 = _m0.settling_velocity
_k1 = _m1.drag_velocity
_k2 = _m0.settling_velocity

@njit(parallel=True, cache=True)
def drive(active, pid_offset, kernel_seed, s_g, s_real_id, p_0, p_1, p_2, p_3, p_4, p_5, out):
    for i in prange(out.shape[0]):
        if active[i]:
            pid = np.uint64(pid_offset) + np.uint64(i)
            acc = _k0(p_0[i], p_2[i], p_3[i], p_4[i])
            acc = acc + _k1(p_0[i], p_2[i], p_3[i], p_4[i], p_5[i], kernel_seed[1], s_real_id, pid, s_g, np.uint64(34))
            acc = acc + _k2(p_1[i], p_2[i], p_3[i], p_4[i])
            out[i] = acc
        else:
            out[i] = 0.0
    return out
'''


def test_rendered_source(three):
    """The three-kernel source is exactly the expected text (module aliases in
    first-use order, the sorted closure, per-call scalars in vocabulary order,
    the module ids as literals, ``acc = k0`` then ``acc = acc + kj``), the
    same input renders the same text, and the seed is an argument: two seed
    tuples give two results from one file.

    Mutants: the seed rendered as a literal -> red (text); the sum rendered as
    ``acc = 0.0`` then ``acc += kj`` -> red (text, and the sign of a zero in
    ``test_generated_equals_hand_written``).
    """
    kernels, layout = C.three_kernels()
    text = render_sum_driver(kernels, layout)
    assert text == EXPECTED_THREE
    assert render_sum_driver(*C.three_kernels()) == text
    assert three.source == text
    data = C.inputs(2_000)
    a = _run(three, data, seeds=C.SEEDS)
    b = _run(three, data, seeds=(0, 12345, 0))
    assert not np.array_equal(a, b)
    assert three.source == text
    assert len(list(three.path.parent.glob(f"{FILE_PREFIX}*.py"))) == 1


# ---------------------------------------------------------------------------
# The closure and the fingerprint
# ---------------------------------------------------------------------------


def test_closure_walk(pkg_root):
    """The walk follows imports of the kernel module's own top-level package at
    every scope (a relative import, a function-level import, a package
    ``__init__`` with a relative import, a recursive import) and stops at the
    standard library, third-party packages, missing packages and ``kelp.api``;
    it imports no module; a plain top-level module follows nothing.

    Mutants: no recursion -> red (``physpkg.d`` missing); function-level
    imports skipped -> red (``physpkg.c`` missing); ``kelp.api`` followed ->
    red (``kelp.api`` in the closure of ``ops_numba``); ``P.n`` probed for a
    module ``P`` that is not a package -> red (``physpkg.c`` imported by the
    walk).
    """
    import physpkg.a
    import solo

    before = set(sys.modules)
    assert kernel_closure([physpkg.a.f]) == ("physpkg", "physpkg.a", "physpkg.b", "physpkg.c",
                                             "physpkg.consts", "physpkg.d")
    assert set(sys.modules) == before, sorted(set(sys.modules) - before)
    assert kernel_closure([solo.k]) == ("solo",)
    assert kernel_closure([settling_velocity, drag_velocity]) == ("tests._physics_drag",
                                                                  "tests._physics_settling")
    inside = kernel_closure([ops_numba.register_physics_modules])
    assert "kelp.numerics.diffusion" in inside
    assert not [m for m in inside if m == "kelp.api" or m.startswith("kelp.api.")]


def test_closure_walk_stops_at_a_submodule_named_in_from_import(pkg_root, monkeypatch):
    """``from P import n`` and ``from . import n`` stop the walk when ``P.n``
    is the stop package, as ``import P.n`` does (``from kelp import api`` in a
    module of ``kelp``); the stop package is moved into ``physpkg`` here, as no
    test writes into ``kelp``.

    Mutant: the resolved ``P.n`` appended without the stop check -> red
    (``physpkg.stop`` in the closure).
    """
    monkeypatch.setattr(dg, "_STOP_PACKAGE", "physpkg.stop")
    _write(pkg_root / "physpkg" / "stop.py", "S = 1\n")
    _write(pkg_root / "physpkg" / "usestop.py",
           "from physpkg import stop\nfrom . import stop as again\n\n\n"
           "def k(x):\n    return x\n")
    importlib.invalidate_caches()
    import physpkg.usestop

    assert kernel_closure([physpkg.usestop.k]) == ("physpkg.usestop",)


def test_fingerprint_follows_the_package_initializers(pkg_root):
    """An edit of the ``__init__.py`` of a package above the kernel module
    changes the fingerprint, also when the kernel module imports nothing from
    it (the initializer runs first and may set what the kernel reads); a
    namespace package above it has nothing to hash.

    Mutant: the package records dropped -> red (the fingerprint unchanged);
    the imports of the packages not followed -> red (an edit of the module
    only the initializer imports leaves the fingerprint unchanged).
    """
    _write(pkg_root / "initpkg" / "__init__.py", "from . import physics\nphysics.SCALE = 2.0\n")
    _write(pkg_root / "initpkg" / "physics.py", "SCALE = 1.0\n\n\ndef k(x):\n    return x * SCALE\n")
    _write(pkg_root / "nsroot" / "inner" / "mod.py", "def k(x):\n    return x\n")
    importlib.invalidate_caches()
    try:
        import initpkg.physics
        import nsroot.inner.mod

        closure = kernel_closure([initpkg.physics.k])
        assert closure == ("initpkg.physics",)
        base = fingerprint("source", closure)
        init = pkg_root / "initpkg" / "__init__.py"
        text = init.read_text()
        init.write_text(text.replace("2.0", "4.25"))
        edited = fingerprint("source", closure)
        init.write_text(text)
        assert edited != base and fingerprint("source", closure) == base
        assert kernel_closure([nsroot.inner.mod.k]) == ("nsroot.inner.mod",)
        assert hashed_modules(("nsroot.inner.mod",)) == ("nsroot.inner.mod",)
        assert len(fingerprint("source", ("nsroot.inner.mod",))) == 32
        # an initializer that takes the value from a module only it imports
        _write(pkg_root / "parentedge" / "__init__.py",
               "from . import physics\nfrom .calibration import C\nphysics.C = C\n")
        _write(pkg_root / "parentedge" / "calibration.py", "C = 2.0\n")
        _write(pkg_root / "parentedge" / "physics.py", "C = 1.0\n\n\ndef k(x):\n    return x * C\n")
        importlib.invalidate_caches()
        import parentedge.physics

        closure = kernel_closure([parentedge.physics.k])
        assert closure == ("parentedge.physics",)
        assert hashed_modules(closure) == ("parentedge", "parentedge.calibration", "parentedge.physics")
        base = fingerprint("source", closure)
        calibration = pkg_root / "parentedge" / "calibration.py"
        calibration.write_text("C = 4.25\n")
        assert fingerprint("source", closure) != base
    finally:
        _drop_modules(["initpkg", "nsroot", "parentedge"])


def test_build_refuses_code_loaded_from_stale_bytecode(pkg_root, generated_folder):
    """A kernel module loaded from a bytecode file that Python accepts for the
    current source (same size, same second) but that does not match it is
    refused before any file is written; loaded from a matching file, it builds.

    Mutant: the check removed -> red (a driver is written from the stale code,
    under the fingerprint of the new source).
    """
    _write(pkg_root / "stalepkg" / "__init__.py", "")
    mod = _write(pkg_root / "stalepkg" / "mod.py", "SCALE = 2.0\n\n\ndef k(x):\n    return x * SCALE\n")
    cached = importlib.util.cache_from_source(str(mod))
    timestamp = py_compile.PycInvalidationMode.TIMESTAMP
    py_compile.compile(str(mod), cfile=cached, doraise=True, invalidation_mode=timestamp)
    before = mod.stat()
    mod.write_text(mod.read_text().replace("2.0", "4.0"))
    os.utime(mod, ns=(before.st_atime_ns, before.st_mtime_ns))
    importlib.invalidate_caches()
    try:
        import stalepkg.mod

        assert stalepkg.mod.SCALE == 2.0  # Python took the stale file
        kernel = bind_kernel(KernelSpec("vertical_velocity", stalepkg.mod.k, ("x",), ("dw",)), 40)
        with pytest.raises(ValueError, match=r"kelp: the kernel module stalepkg\.mod was loaded from "
                                             r"the bytecode file .*\.pyc, which does not match its "
                                             r"source"):
            SumDriver([kernel], SumLayout(particle=("x",)))
        assert list(generated_folder.iterdir()) == []
        py_compile.compile(str(mod), cfile=cached, doraise=True, invalidation_mode=timestamp)
        _drop_modules(["stalepkg"])
        importlib.invalidate_caches()
        import stalepkg.mod

        assert stalepkg.mod.SCALE == 4.0
        kernel = bind_kernel(KernelSpec("vertical_velocity", stalepkg.mod.k, ("x",), ("dw",)), 40)
        assert SumDriver([kernel], SumLayout(particle=("x",))).created
    finally:
        _drop_modules(["stalepkg"])


def test_stale_bytecode_follows_the_interpreter_policy(tmp_path, monkeypatch):
    """Bytecode is judged stale only when Python would load it: a checked
    hash-based file only under the policy ``never``, an unchecked one unless
    the policy is ``always``; a file matching its source never.

    Mutant: the policy ignored (checked files skipped, unchecked always
    used) -> red (``never`` with a checked file, ``always`` with an
    unchecked one).
    """
    src = _write(tmp_path / "hashmod.py", "SCALE = 2.0\n")
    cached = tmp_path / "hashmod.pyc"

    def module():
        spec = importlib.util.spec_from_file_location("hashmod", src)
        spec.cached = str(cached)
        return types.SimpleNamespace(__spec__=spec)

    def stale(mode, policy, edit):
        src.write_text("SCALE = 2.0\n")
        py_compile.compile(str(src), cfile=str(cached), doraise=True, invalidation_mode=mode)
        if edit:
            src.write_text("SCALE = 4.0\n")
        monkeypatch.setattr(dg, "_imp", types.SimpleNamespace(check_hash_based_pycs=policy))
        return dg._loaded_code_is_stale(module()) is not None

    checked = py_compile.PycInvalidationMode.CHECKED_HASH
    unchecked = py_compile.PycInvalidationMode.UNCHECKED_HASH
    expect = {("checked", "default"): False, ("checked", "always"): False, ("checked", "never"): True,
              ("unchecked", "default"): True, ("unchecked", "always"): False,
              ("unchecked", "never"): True}
    for (kind, policy), result in expect.items():
        mode = checked if kind == "checked" else unchecked
        assert stale(mode, policy, edit=True) is result, (kind, policy)
        assert stale(mode, policy, edit=False) is False, (kind, policy)


def test_stale_bytecode_check_covers_the_fixed_dependencies(monkeypatch, generated_folder):
    """``build`` checks the bytecode of every module the fingerprint hashes,
    the fixed dependencies included (an edit of an overload is as stale as an
    edit of a kernel).

    Mutant: the fixed dependencies left out of the check -> red.
    """
    import tests._physics_settling as settling

    checked = []
    real = dg._loaded_code_is_stale
    monkeypatch.setattr(dg, "_loaded_code_is_stale", lambda m: checked.append(m.__name__) or real(m))
    dg.build("x = 1\n", ("tests._physics_settling",))
    assert set(FIXED_DEPENDENCIES) <= set(checked) and settling.__name__ in checked
    assert "tests" in checked  # the package above the kernel module


def test_build_refuses_a_module_with_a_dispatcher(pkg_root, generated_folder):
    """A Numba dispatcher with ``cache=True`` that a kernel calls (by its
    imported name, or as an attribute of its module through a helper) is
    refused before any file is written, naming the module and the function:
    its own cache does not follow the sources the driver hashes.  One the
    kernels never name (Python-side setup) is accepted.

    Mutant: the check removed -> red (a driver is written); every cached
    dispatcher of the closure refused -> red (the setup-only module refused);
    module attributes not followed -> red (``helpers.scale`` accepted).
    """
    _write(pkg_root / "jitpkg" / "__init__.py", "")
    _write(pkg_root / "jitpkg" / "helpers.py",
           "from numba import njit\n\nC = 2.0\n\n\n@njit(cache=True)\ndef scale(x):\n    return x * C\n")
    _write(pkg_root / "jitpkg" / "kern.py",
           "from .helpers import scale\n\n\ndef k(x):\n    return scale(x)\n")
    _write(pkg_root / "jitpkg" / "attr.py",
           "from . import helpers\n\n\ndef _h(x):\n    return helpers.scale(x)\n\n\n"
           "def k(x):\n    return _h(x)\n")
    _write(pkg_root / "jitpkg" / "setup.py",
           "from numba import njit\n\nC = 2.0\n\n\n@njit(cache=True)\ndef prepare_table():\n"
           "    return 42\n\n\ndef k(x):\n    return x * C\n")
    importlib.invalidate_caches()
    try:
        import jitpkg.kern

        kernel = bind_kernel(KernelSpec("vertical_velocity", jitpkg.kern.k, ("x",), ("dw",)), 40)
        import jitpkg.attr
        import jitpkg.setup

        by_attribute = bind_kernel(KernelSpec("vertical_velocity", jitpkg.attr.k, ("x",), ("dw",)), 40)
        setup_only = bind_kernel(KernelSpec("vertical_velocity", jitpkg.setup.k, ("x",), ("dw",)), 40)
        if numba.config.DISABLE_JIT:  # njit returns the plain function: nothing to refuse
            assert SumDriver([kernel], SumLayout(particle=("x",))).created
            return
        refusal = (r"kelp: the kernel module jitpkg\.helpers defines the compiled function 'scale' "
                   r"with a disk cache of its own .* that a kernel calls")
        for bound in (kernel, by_attribute):
            with pytest.raises(ValueError, match=refusal):
                SumDriver([bound], SumLayout(particle=("x",)))
        assert list(generated_folder.iterdir()) == []
        assert jitpkg.setup.prepare_table() == 42
        driver = SumDriver([setup_only], SumLayout(particle=("x",)))
        out = driver(np.ones(1, dtype=np.bool_), {"x": np.ones(1)}, np.empty(1))
        assert out[0] == 2.0
    finally:
        _drop_modules(["jitpkg"])


def test_fingerprint_follows_its_inputs(pkg_root):
    """The fingerprint changes with an edit of a module the kernel imports, of
    the kernel module, of the rendered source, of the Numba version and of
    a fixed dependency's source; not with an edit of a module of the package
    the kernel does not import.

    Mutants: each record of the hash dropped (the closure's modules, the
    source, the Numba version, the fixed dependencies) -> its case red.
    """
    import physpkg.a

    closure = kernel_closure([physpkg.a.f])
    base = fingerprint("source", closure)
    assert len(base) == 32 and int(base, 16) >= 0
    assert fingerprint("source", closure) == base

    pkg = pkg_root / "physpkg"
    edits = {}
    for name, old, new in (("b.py", "B = 1", "B = 2"), ("a.py", "SCALE = 1.5", "SCALE = 2.5")):
        text = (pkg / name).read_text()
        (pkg / name).write_text(text.replace(old, new))
        edits[name] = fingerprint("source", closure)
        (pkg / name).write_text(text)
    assert edits["b.py"] != base
    assert edits["a.py"] != base
    assert fingerprint("source", closure) == base

    (pkg / "e.py").write_text("E = 2\n")
    assert fingerprint("source", closure) == base

    assert fingerprint("source edited", closure) != base

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(numba, "__version__", numba.__version__ + ".post1")
        assert fingerprint("source", closure) != base

    real = dg._source_bytes
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dg, "_source_bytes",
                   lambda name: real(name) + (b"#" if name == "kelp.numerics.diffusion" else b""))
        assert fingerprint("source", closure) != base


def _kelp_imports(source: str, module: str):
    """Every ``kelp`` module that ``source`` (the text of ``module``) imports."""
    import ast

    package = module.rpartition(".")[0]
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = (importlib.util.resolve_name("." * node.level + (node.module or ""), package)
                    if node.level else node.module)
            for alias in node.names:
                sub = f"{base}.{alias.name}"
                try:
                    is_module = importlib.util.find_spec(sub) is not None
                except (ImportError, ValueError):
                    is_module = False
                found.add(sub if is_module else base)
    return {m for m in found if m == "kelp" or m.startswith("kelp.")}


def test_fixed_dependencies_cover_the_backend():
    """Every ``kelp`` module that ``ops_numba.py`` and ``driver_gen.py`` import
    is in ``FIXED_DEPENDENCIES`` (its source is hashed) or is a package whose
    own code the compiled driver does not contain (``kelp.api``,
    ``kelp.backends.numba``).

    Mutant: ``ops_numba`` importing ``kelp.numerics.beaching`` without the
    tuple -> red (checked here on its source with that line added).
    """
    allowed = set(FIXED_DEPENDENCIES) | {"kelp.api", "kelp.backends.numba"}
    for module in (ops_numba, dg):
        source = Path(module.__file__).read_text()
        uncovered = _kelp_imports(source, module.__name__) - allowed
        assert not uncovered, (module.__name__, uncovered)
    mutant = Path(ops_numba.__file__).read_text() + "\nfrom kelp.numerics import beaching\n"
    assert _kelp_imports(mutant, ops_numba.__name__) - allowed == {"kelp.numerics.beaching"}


def test_sourceless_module_refused(tmp_path, monkeypatch, generated_folder):
    """A kernel module imported from a legacy ``.pyc`` (no ``.py``) is refused
    with the message that names the module and the rule, before any file is
    written.

    Mutant: hashing the module's ``origin`` whatever its suffix -> accepted
    (red: no error, a driver written).
    """
    src = _write(tmp_path / "src" / "sourceless_kernel.py", "def k(a):\n    return a\n")
    pyc_dir = tmp_path / "pyc"
    pyc_dir.mkdir()
    py_compile.compile(str(src), cfile=str(pyc_dir / "sourceless_kernel.pyc"), doraise=True)
    monkeypatch.syspath_prepend(str(pyc_dir))
    importlib.invalidate_caches()
    try:
        mod = importlib.import_module("sourceless_kernel")
        assert mod.__spec__.origin.endswith(".pyc")
        kernel = bind_kernel(KernelSpec("vertical_velocity", mod.k, ("d_eq",), ("dw",)), 40)
        with pytest.raises(ValueError, match=r"kelp: the kernel module sourceless_kernel has no "
                                             r"Python source file \(.*\.pyc\); the generated "
                                             r"driver hashes the source"):
            SumDriver([kernel], SumLayout(particle=("d_eq",)))
    finally:
        _drop_modules(["sourceless_kernel"])
    assert list(generated_folder.iterdir()) == []


# ---------------------------------------------------------------------------
# The folder, the create, the import, the cleanup
# ---------------------------------------------------------------------------


def test_generated_dir_chain(tmp_path, monkeypatch):
    """``KELP_GENERATED_DIR`` wins over ``NUMBA_CACHE_DIR``, which wins over
    ``XDG_CACHE_HOME``, which wins over the home folder's ``.cache``; an empty variable counts
    as unset; the folder is created.

    Mutant: ``NUMBA_CACHE_DIR`` read first -> red.
    """
    kelp_dir, numba_dir, xdg, home = (tmp_path / n for n in ("kelp", "numba", "xdg", "home"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("KELP_GENERATED_DIR", str(kelp_dir))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(numba_dir))
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg))
    assert generated_dir() == kelp_dir.resolve() and kelp_dir.is_dir()
    monkeypatch.setenv("KELP_GENERATED_DIR", "")
    assert generated_dir() == (numba_dir / "kelp_generated").resolve()
    monkeypatch.delenv("NUMBA_CACHE_DIR")
    assert generated_dir() == (xdg / "kelp" / "generated").resolve()
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    assert generated_dir() == (home / ".cache" / "kelp" / "generated").resolve()
    monkeypatch.setenv("KELP_GENERATED_DIR", str(Path("~") / "gen"))
    assert generated_dir() == (home / "gen").resolve()


def test_create_race_and_mode(generated_folder, monkeypatch):
    """When another process links the driver between this process's check and
    its link, ``build`` reports ``created=False``, leaves no temporary file
    and imports the existing file; a created file has mode ``0o644``.

    Mutants: ``FileExistsError`` re-raised -> red; the temporary file not
    removed -> red; no ``chmod`` -> red (``0o600`` from ``mkstemp``).
    """
    source, closure = _settling_source()
    real_link = os.link

    def racing_link(src, dst, *args, **kwargs):
        real_link(src, dst)                   # the other process wins
        raise FileExistsError(17, "File exists", str(dst))

    monkeypatch.setattr(os, "link", racing_link)
    gen = build(source, closure)
    monkeypatch.setattr(os, "link", real_link)
    assert gen.created is False
    assert gen.path.exists() and Path(gen.module.__file__) == gen.path
    assert list(generated_folder.glob("*.tmp")) == []

    other = generated_folder / "fresh"
    gen2 = build(source, closure, folder=other)
    assert gen2.created is True
    assert stat.S_IMODE(gen2.path.stat().st_mode) == 0o644
    assert gen2.path.read_text() == source
    assert list(other.glob("*.tmp")) == []


def test_unwritable_folder_refused(generated_folder, monkeypatch):
    """A folder where no file can be created is refused with a ``RuntimeError``
    naming the folder and ``KELP_GENERATED_DIR``.

    Mutant: the ``PermissionError`` passed through bare -> red.
    """
    source, closure = _settling_source()

    def denied(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(tempfile, "mkstemp", denied)
    with pytest.raises(RuntimeError, match=rf"cannot write the generated driver into "
                                           rf"{generated_folder.resolve()} .*set KELP_GENERATED_DIR"):
        build(source, closure)


def test_import_retried_after_concurrent_cleanup(generated_folder, monkeypatch):
    """A driver file removed between its creation and its import (a concurrent
    cleanup) is created again and imported; the failed attempt leaves no
    module of that name in ``sys.modules``.

    Mutants: no retry -> red (``FileNotFoundError``); the module registered in
    ``sys.modules`` before it is executed -> red (found at the retry).
    """
    source, closure = _settling_source()
    real_exec = dg._exec_module
    seen, attempts = [], []

    def flaky(loader, module):
        # a module of that name from another folder may be loaded (an earlier
        # build); the one being imported, or a failed attempt, must not be
        attempts.append(module)
        seen.append(any(sys.modules.get(module.__name__) is m for m in attempts))
        if len(seen) == 1:
            os.unlink(module.__file__)
            raise FileNotFoundError(2, "No such file", module.__file__)
        real_exec(loader, module)

    monkeypatch.setattr(dg, "_exec_module", flaky)
    gen = build(source, closure)
    assert seen == [False, False]
    assert gen.path.exists() and gen.created
    assert sys.modules[f"{FILE_PREFIX}{gen.fingerprint}"] is gen.module
    assert hasattr(gen.module, "drive")


def test_reuse_never_touches_the_source():
    """A second build of the same source leaves the driver file's
    modification time, size and inode unchanged (Numba's cache index stores
    them) and moves the last-use stamp forward.

    Mutant: ``os.utime`` of the driver file on reuse -> red.
    """
    source, closure = _settling_source()
    first = build(source, closure)
    stamp = first.path.with_suffix(".used")
    back = time.time() - 3600.0
    os.utime(first.path, (back, back))
    os.utime(stamp, (back, back))
    before, stamp_before = first.path.stat(), stamp.stat()
    second = build(source, closure)
    after = second.path.stat()
    assert second.created is False and second.module is first.module
    assert (after.st_mtime_ns, after.st_size, after.st_ino) == (
        before.st_mtime_ns, before.st_size, before.st_ino)
    assert stamp.stat().st_mtime_ns > stamp_before.st_mtime_ns


def test_foreign_stamp_ignored(monkeypatch):
    """A stamp that cannot be touched (a folder warmed by another user) does
    not stop the reuse of an existing driver; when this process has just
    created the driver, it is a folder error.

    Mutant: every ``OSError`` of the stamp raised -> red (reuse); every one
    ignored -> red (creation).
    """
    source, closure = _settling_source()
    first = build(source, closure)

    def denied(*args, **kwargs):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(os, "utime", denied)
    again = build(source, closure)
    assert again.created is False and again.module is first.module
    with pytest.raises(RuntimeError, match="cannot write the generated driver"):
        build(source, closure, folder=first.path.parent / "other")


def test_same_source_two_folders(tmp_path):
    """One source built in two folders in one process: each result's module is
    imported from its own file.

    Mutant: a module reused from ``sys.modules`` by its name only -> red (the
    second result's module is the first folder's file).
    """
    source, closure = _settling_source()
    a = build(source, closure, folder=tmp_path / "a")
    b = build(source, closure, folder=tmp_path / "b")
    assert a.fingerprint == b.fingerprint and a.path != b.path
    assert Path(a.module.__file__) == a.path
    assert Path(b.module.__file__) == b.path
    assert build(source, closure, folder=tmp_path / "b").module is b.module


def _age(path: Path, days: float, now: float) -> Path:
    t = now - days * DAY
    os.utime(path, (t, t))
    return path


def test_cleanup_expands_the_folder(tmp_path, monkeypatch):
    """An explicit folder is expanded (a leading ``~`` is the home folder) and
    made absolute, as ``build`` does with its folder.

    Mutant: ``Path(folder)`` without ``expanduser`` -> red (nothing removed).
    """
    now = time.time()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    fp = hashlib.sha256(b"tilde").hexdigest()[:32]
    old = _age(_write(tmp_path / "home" / "gen" / f"{FILE_PREFIX}{fp}.py", "x = 1\n"), 31, now)
    removed = clean_generated(Path("~") / "gen", now=now)
    assert removed == (old.resolve(),) and not old.exists()


def test_cleanup_rule(tmp_path, monkeypatch):
    """``clean_generated`` removes a driver whose last use (the newer of the
    file and its stamp) is older than 30 days, with its stamp and its
    ``__pycache__`` files, and a temporary file older than one day; it keeps
    a driver with a fresh stamp, a younger driver, the drivers in ``keep``, a
    fresh temporary file, every other name, subfolders and the files under
    ``NUMBA_CACHE_DIR``; one removal refused does not stop the others.

    Mutants: the age from the ``.py`` only -> red; ``keep`` ignored -> red;
    the pattern ``kelp_gen_drv_*`` -> red (``kelp_gen_drv_short.py`` removed).
    """
    now = time.time()
    folder = tmp_path / "gen"
    (folder / "__pycache__").mkdir(parents=True)
    h = {n: hashlib.sha256(n.encode()).hexdigest()[:32] for n in
         ("old", "fresh_stamp", "young", "keep", "denied")}

    def driver(name, py_days, stamp_days=None):
        py = _age(_write(folder / f"{FILE_PREFIX}{h[name]}.py", "x = 1\n"), py_days, now)
        stamp = None
        if stamp_days is not None:
            stamp = _age(_write(folder / f"{FILE_PREFIX}{h[name]}.used", ""), stamp_days, now)
        return py, stamp

    old_py, old_stamp = driver("old", 31, 31)
    old_cache = [_write(folder / "__pycache__" / f"{FILE_PREFIX}{h['old']}.{s}", "")
                 for s in ("cpython-313.pyc", "drive-13.py313.nbi", "drive-13.py313.1.nbc")]
    fresh_py, fresh_stamp = driver("fresh_stamp", 31, 1)
    young_py, _ = driver("young", 29)
    keep_py, keep_stamp = driver("keep", 40, 40)
    denied_py, _ = driver("denied", 31)
    old_tmp = _age(_write(folder / f"{FILE_PREFIX}{h['old']}.abc123.tmp", ""), 2, now)
    new_tmp = _age(_write(folder / f"{FILE_PREFIX}{h['young']}.def456.tmp", ""), 0.5, now)
    others = [_age(_write(folder / "other.py", ""), 99, now),
              _age(_write(folder / f"{FILE_PREFIX}short.py", ""), 99, now),
              _age(_write(folder / "sub" / f"{FILE_PREFIX}{h['old']}.py", ""), 99, now)]
    numba_dir = tmp_path / "numba"
    others.append(_age(_write(numba_dir / f"{FILE_PREFIX}{h['old']}.py", ""), 99, now))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(numba_dir))

    real_unlink = os.unlink

    def unlink(path, *args, **kwargs):
        if Path(path) == denied_py:
            raise PermissionError(13, "Permission denied", str(path))
        return real_unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "unlink", unlink)
    removed = clean_generated(folder, keep=(h["keep"],), now=now)
    monkeypatch.setattr(os, "unlink", real_unlink)

    assert set(removed) == {old_py, old_stamp, old_tmp, *old_cache}
    for gone in (old_py, old_stamp, old_tmp, *old_cache):
        assert not gone.exists()
    for kept in (fresh_py, fresh_stamp, young_py, keep_py, keep_stamp, denied_py, new_tmp,
                 *others):
        assert kept.exists(), kept
    assert clean_generated(folder, keep=h["keep"], now=now) == (denied_py,)
    assert keep_py.exists()


def test_build_never_cleans(generated_folder):
    """``build`` removes nothing: an old driver (file and stamp 31 days back)
    and an old temporary file survive the build of another source.

    Mutant: ``build`` calling ``clean_generated`` -> red.
    """
    now = time.time()
    fp = "0123456789abcdef0123456789abcdef"
    old_py = _age(_write(generated_folder / f"{FILE_PREFIX}{fp}.py", "x = 1\n"), 31, now)
    old_stamp = _age(_write(generated_folder / f"{FILE_PREFIX}{fp}.used", ""), 31, now)
    old_tmp = _age(_write(generated_folder / f"{FILE_PREFIX}{fp}.xyz.tmp", ""), 2, now)
    source, closure = _settling_source()
    gen = build(source, closure)
    assert gen.created and gen.fingerprint != fp
    assert old_py.exists() and old_stamp.exists() and old_tmp.exists()


def test_generated_files_stay_in_tmp(generated_folder):
    """A driver built with the test's ``KELP_GENERATED_DIR`` lands in that
    folder (and the autouse fixture finds no generated source elsewhere).

    Mutant: ``generated_dir`` reading ``NUMBA_CACHE_DIR`` before
    ``KELP_GENERATED_DIR`` -> red (here and at the teardown check).
    """
    driver = SumDriver([_settling_kernel()], LAYOUT_1)
    assert driver.path.parent == generated_folder.resolve()
    assert driver.path.with_suffix(".used").exists()


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------


def test_call_refusals(three, one):
    """Every wrong argument of a call is refused with a ``ValueError`` naming
    it, before the compiled code runs; a driver whose kernels draw nothing
    runs without seeds.
    """
    data = C.inputs(64)
    P = 64
    good = dict(active=data["active"], particle=C.particle_arrays(data), out=np.empty(P),
                pid_offset=0, scalars=dict(C.SCALARS), seeds=C.SEEDS)

    def call(**change):
        args = {**good, **change}
        return three(args.pop("active"), args.pop("particle"), args.pop("out"), **args)

    def particle(**change):
        return {**C.particle_arrays(data), **change}

    cases = [
        (dict(particle=particle(rho_p=data["rho_p"].astype(np.float32))), r"particle\['rho_p'\]"),
        (dict(particle=particle(rho_p=data["rho_p"][:-1].copy())), r"particle\['rho_p'\] has length"),
        (dict(particle=particle(rho_p=np.empty(2 * P)[::2])), r"particle\['rho_p'\] must be C-contig"),
        (dict(particle={k: v for k, v in particle().items() if k != "nu_w"}), "'nu_w' is missing"),
        (dict(particle=particle(extra=data["nu_w"])), "unknown array 'extra'"),
        (dict(active=data["active"].astype(np.int8)), "active must be"),
        (dict(active=data["active"][:-1].copy()), "active has length"),
        (dict(out=np.empty(P, dtype=np.float32)), "out must be"),
        (dict(scalars={"real_id": 3}), "scalars: the value 'g' is missing"),
        (dict(scalars={**C.SCALARS, "bogus": 1}), "scalars: unknown name 'bogus'"),
        (dict(scalars={**C.SCALARS, "g": True}), r"scalars\['g'\] must be an integer"),
        (dict(scalars={**C.SCALARS, "g": 1.5}), r"scalars\['g'\] must be an integer"),
        (dict(scalars={**C.SCALARS, "real_id": -1}), r"scalars\['real_id'\] must be an integer"),
        (dict(scalars={**C.SCALARS, "g": 2 ** 64}), r"scalars\['g'\] must be an integer"),
        (dict(seeds=(0, 1)), "seeds: 2 given"),
        (dict(seeds=None), "seeds: missing"),
        (dict(seeds=(0, True, 0)), r"seeds\[1\] must be an integer"),
        (dict(seeds=(0, -5, 0)), r"seeds\[1\] must be an integer"),
        (dict(seeds=(0, 2 ** 64, 0)), r"seeds\[1\] must be an integer"),
        (dict(pid_offset=-1), "pid_offset must be an integer"),
        (dict(pid_offset=True), "pid_offset must be an integer"),
        (dict(pid_offset=1.0), "pid_offset must be an integer"),
        (dict(pid_offset=2 ** 64), "pid_offset must be an integer"),
    ]
    for change, message in cases:
        with pytest.raises(ValueError, match=message):
            call(**change)
    out = np.empty(P)
    one(data["active"], {n: data[n] for n in LAYOUT_1.particle}, out, pid_offset=2 ** 64 - P)
    assert np.isfinite(out).all()


def test_float_scalars_of_a_call(pkg_root, generated_folder):
    """A kernel that reads the float per-call scalars ``dt`` and ``t`` gets
    them as float64 (an integer value is a real number too); a ``bool``, a
    string or a missing value is refused with a ``ValueError`` naming it.

    Mutant: ``_as_float64`` accepting a ``bool`` -> red (``True`` runs).
    """
    _write(pkg_root / "scalarkern.py",
           "from kelp.api import ops\n\n\ndef k(x, dt, t):\n    return x * dt + t\n")
    importlib.invalidate_caches()
    import scalarkern

    try:
        kernel = bind_kernel(KernelSpec("vertical_velocity", scalarkern.k, ("x", "dt", "t"),
                                        ("dw",)), 40)
        driver = SumDriver([kernel], SumLayout(particle=("x",)))
        x = np.linspace(-1.0, 1.0, 16)
        active = np.ones(16, dtype=bool)
        out = np.empty(16)
        driver(active, {"x": x}, out, pid_offset=0, scalars={"dt": 2.5, "t": 1})
        assert _bits(out).tolist() == _bits(x * 2.5 + 1.0).tolist()
        for scalars, message in (({"dt": True, "t": 1.0}, r"scalars\['dt'\] must be a real number"),
                                 ({"dt": 2.5, "t": "1"}, r"scalars\['t'\] must be a real number"),
                                 ({"dt": 2.5}, "the value 't' is missing")):
            with pytest.raises(ValueError, match=message):
                driver(active, {"x": x}, np.empty(16), pid_offset=0, scalars=scalars)
    finally:
        _drop_modules(["scalarkern"])


# ---------------------------------------------------------------------------
# Compiled identity
# ---------------------------------------------------------------------------


@njit(parallel=True)
def _hand_written(active, pid_offset, kernel_seed, real_id, g, d_eq, d_small, rho_p, rho_w, nu_w,
                  sigma_w, out):
    for i in prange(out.shape[0]):
        if active[i]:
            pid = pid_offset + np.uint64(i)
            acc = settling_velocity(d_eq[i], rho_p[i], rho_w[i], nu_w[i])
            acc = acc + drag_velocity(d_eq[i], rho_p[i], rho_w[i], nu_w[i], sigma_w[i],
                                      kernel_seed[1], real_id, pid, g, np.uint64(34))
            acc = acc + settling_velocity(d_small[i], rho_p[i], rho_w[i], nu_w[i])
            out[i] = acc
        else:
            out[i] = 0.0
    return out


def test_generated_equals_hand_written(three):
    """The generated driver equals, bit for bit, a hand-written parallel loop
    with the same calls in the same order (``P = 100,000``, signed zeros
    included: the first particles sum three negative zeros).

    Mutants: the renderer reverses the sum order -> red (rounding differs for
    some particles); two inputs swapped in ``render_call`` -> red; the sum as
    ``acc = 0.0`` then ``acc += kj`` -> red (``+0.0`` for ``-0.0``).
    """
    ops_numba.register_physics_modules(("tests._physics_drag", "tests._physics_settling"))
    data = C.inputs(100_000)
    got = _run(three, data)
    want = _hand_written(data["active"], np.uint64(1000), np.array(C.SEEDS, dtype=np.uint64),
                         np.uint64(C.SCALARS["real_id"]), np.uint64(C.SCALARS["g"]),
                         *[data[n] for n in C.PARTICLE], np.empty(100_000))
    assert np.signbit(got[:C.N_EDGE]).any()
    assert np.array_equal(_bits(got), _bits(want))


def test_generated_equals_python_reference(three):
    """The generated driver equals, bit for bit, a Python loop over the Python
    bodies of the three kernels summed in the same order (``P = 20,000``).

    Mutant: the ``cbrt`` operation compiled through ``pow`` -> red.
    """
    data = C.inputs(20_000)
    got = _run(three, data)
    want = C.python_reference(data, pid_offset=1000)
    assert np.array_equal(_bits(got), _bits(want))


@jit_only
def test_thread_count_independent(three):
    """One thread and ``min(4, NUMBA_NUM_THREADS)`` threads give the same bytes.

    Mutant: ``pid`` rendered from ``numba.get_thread_id()`` -> red.
    """
    data = C.inputs(100_000)
    saved = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        a = _run(three, data)
        numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
        b = _run(three, data)
    finally:
        numba.set_num_threads(saved)
    assert np.array_equal(_bits(a), _bits(b))


def test_inactive_and_offset(three):
    """Inactive particles get ``+0.0``; a call over the particles ``[k:]`` with
    ``pid_offset + k`` equals the slice ``[k:]`` of the full call (shards draw
    the same numbers).

    Mutant: ``pid = i`` (the offset dropped) -> red.
    """
    data = C.inputs(10_000)
    full = _run(three, data, pid_offset=1000)
    inactive = ~data["active"]
    assert inactive.any()
    assert (full[inactive] == 0.0).all() and not np.signbit(full[inactive]).any()
    k = 3001
    part = {name: np.ascontiguousarray(v[k:]) for name, v in data.items()}
    tail = _run(three, part, pid_offset=1000 + k)
    assert np.array_equal(_bits(tail), _bits(full[k:]))


# ---------------------------------------------------------------------------
# Across processes
# ---------------------------------------------------------------------------


CACHE_SCRIPT = '''\
import hashlib, json
import numpy as np
from kelp.api import KernelSpec
from kelp.backends.numba.driver_gen import SumDriver, SumLayout, bind_kernel
import physpkg.settle as settle
from tests._physics_cases import inputs

P = 2000
data = inputs(P)
names = ("d_eq", "rho_p", "rho_w", "nu_w")
kernel = bind_kernel(KernelSpec("vertical_velocity", settle.settling_velocity, names, ("dw",)), 40)
driver = SumDriver([kernel], SumLayout(particle=names))
out = np.empty(P)
driver(data["active"], {n: data[n] for n in names}, out)
ref = np.empty(P)
for i in range(P):
    ref[i] = (settle.settling_velocity(*(data[n][i] for n in names)) if data["active"][i] else 0.0)
stats = driver.drive.stats
print(json.dumps(dict(created=driver.created, path=str(driver.path),
                      hits=sum(stats.cache_hits.values()), misses=sum(stats.cache_misses.values()),
                      sha=hashlib.sha256(out.tobytes()).hexdigest(),
                      sha_ref=hashlib.sha256(ref.tobytes()).hexdigest())))
'''


def _last_json(proc: subprocess.CompletedProcess):
    assert proc.returncode == 0, proc.stderr[-3000:]
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    assert lines, (proc.stdout[-2000:], proc.stderr[-2000:])
    return json.loads(lines[-1])


@jit_only
def test_cache_hit_and_stale_physics_across_processes(tmp_path):
    """Four processes in turn, one folder of generated files and one Numba
    cache: the first creates and compiles the driver, the second loads it
    from the cache; after an edit of a constant in a helper module the kernel
    imports, the third builds another driver whose result is the edited
    physics; with the text restored, the fourth loads the first driver again.

    Mutant: the closure's sources left out of the fingerprint -> red (the
    third process reuses the first driver and its compiled code:
    ``sha == sha_1 != sha_ref``).
    """
    root = tmp_path / "pkgroot"
    settle = (REPO / "tests" / "_physics_settling.py").read_text()
    edited = settle.replace("from kelp.api import ops\n",
                            "from kelp.api import ops\n\nfrom .helpers import gravity\n")
    edited = edited.replace("\nG = 9.80665\n", "\n")
    edited = edited.replace("(ops.abs(drho_rel) * G)", "gravity(ops.abs(drho_rel))")
    assert "gravity(ops.abs(drho_rel))" in edited and "G =" not in edited
    _write(root / "physpkg" / "__init__.py", "")
    _write(root / "physpkg" / "settle.py", edited)
    helpers = _write(root / "physpkg" / "helpers.py",
                     "G = 9.80665\n\n\ndef gravity(x):\n    return x * G\n")
    script = _write(tmp_path / "run_cache.py", CACHE_SCRIPT)
    env = _child_env(KELP_GENERATED_DIR=tmp_path / "gen", NUMBA_CACHE_DIR=tmp_path / "numba")
    env["PYTHONPATH"] = os.pathsep.join([str(root)] + sys.path)

    def process():
        return _last_json(subprocess.run([sys.executable, str(script)], capture_output=True,
                                         text=True, cwd=str(tmp_path), env=env, timeout=600))

    r1 = process()
    assert (r1["created"], r1["misses"], r1["hits"]) == (True, 1, 0), r1
    assert r1["sha"] == r1["sha_ref"]
    r2 = process()
    assert (r2["path"], r2["created"], r2["hits"], r2["misses"]) == (r1["path"], False, 1, 0), r2
    assert r2["sha"] == r1["sha"]
    original = helpers.read_text()
    helpers.write_text(original.replace("G = 9.80665", "G = 9.8066"))
    r3 = process()
    assert r3["path"] != r1["path"] and r3["created"], r3
    assert r3["sha"] == r3["sha_ref"] != r1["sha"]
    helpers.write_text(original)
    r4 = process()
    assert (r4["path"], r4["created"], r4["hits"], r4["misses"]) == (r1["path"], False, 1, 0), r4
    assert r4["sha"] == r1["sha"]


CONCURRENT_SCRIPT = '''\
import hashlib, json, os, sys, tempfile, time
import numpy as np
from tests import _physics_cases as C
from kelp.backends.numba.driver_gen import SumDriver

go, barrier = sys.argv[1], sys.argv[2]
kernels, layout = C.three_kernels()
real_mkstemp = tempfile.mkstemp


def held_mkstemp(*args, **kwargs):
    # both processes hold here, after their check that no driver exists and
    # before their link: the worst interleaving of a concurrent first start
    result = real_mkstemp(*args, **kwargs)
    open(os.path.join(barrier, "at_%d" % os.getpid()), "w").close()
    t0 = time.monotonic()
    while len(os.listdir(barrier)) < 2:
        if time.monotonic() - t0 > 60:
            raise SystemExit("barrier: the other process never arrived")
        time.sleep(0.01)
    return result


tempfile.mkstemp = held_mkstemp
print("ready", flush=True)
t0 = time.monotonic()
while not os.path.exists(go):
    if time.monotonic() - t0 > 60:
        raise SystemExit("no go file")
    time.sleep(0.01)
driver = SumDriver(kernels, layout)
data = C.inputs(2000)
out = np.empty(2000)
driver(data["active"], C.particle_arrays(data), out, pid_offset=1000, scalars=C.SCALARS,
       seeds=C.SEEDS)
print(json.dumps(dict(created=driver.created, path=str(driver.path),
                      sha=hashlib.sha256(out.tobytes()).hexdigest())), flush=True)
'''


def test_concurrent_first_start(tmp_path):
    """Two processes build the same driver at once on a fresh folder (each with
    its own Numba cache), both past their check that no file exists before
    either links: exactly one creates the file, both import it and compute
    the same bytes; one driver file and no temporary file remain.

    Mutant: ``os.replace`` instead of ``os.link`` -> both report ``created``
    (red).
    """
    gen = tmp_path / "gen"
    barrier = tmp_path / "barrier"
    barrier.mkdir()
    go = tmp_path / "go"
    script = _write(tmp_path / "run_concurrent.py", CONCURRENT_SCRIPT)
    procs = []
    for j in range(2):
        env = _child_env(KELP_GENERATED_DIR=gen, NUMBA_CACHE_DIR=tmp_path / f"numba_{j}")
        procs.append(subprocess.Popen([sys.executable, str(script), str(go), str(barrier)],
                                      stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                      cwd=str(tmp_path), env=env))
    try:
        for p in procs:
            line = p.stdout.readline()
            assert line.strip() == "ready", (line, p.stderr.read()[-3000:] if p.poll() else "")
        go.write_text("go")
        results = []
        for p in procs:
            stdout, stderr = p.communicate(timeout=600)
            assert p.returncode == 0, stderr[-3000:]
            results.append(json.loads([ln for ln in stdout.splitlines() if ln.startswith("{")][-1]))
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
                p.wait()
    assert sorted(r["created"] for r in results) == [False, True], results
    assert results[0]["path"] == results[1]["path"]
    assert results[0]["sha"] == results[1]["sha"]
    assert len(list(gen.glob(f"{FILE_PREFIX}*.py"))) == 1
    assert list(gen.glob("*.tmp")) == []


NOJIT_SCRIPT = '''\
import sys
import numpy as np
import numba
from tests import _physics_cases as C
from kelp.backends.numba.driver_gen import SumDriver

assert numba.config.DISABLE_JIT
data = C.inputs(5000)
driver = SumDriver(*C.three_kernels())
out = np.empty(5000)
driver(data["active"], C.particle_arrays(data), out, pid_offset=1000, scalars=C.SCALARS,
       seeds=C.SEEDS)
np.save(sys.argv[1], out)
'''


@jit_only
def test_no_jit_bytes_equal_jit(three, tmp_path):
    """The driver run with ``NUMBA_DISABLE_JIT=1`` in a subprocess (the Python
    bodies of every operation) gives the same bytes as the compiled driver.

    Mutant: the ``cbrt`` operation compiled through ``pow`` -> red.
    """
    script = _write(tmp_path / "run_nojit.py", NOJIT_SCRIPT)
    target = tmp_path / "out_nojit.npy"
    proc = subprocess.run([sys.executable, str(script), str(target)], capture_output=True,
                          text=True, cwd=str(tmp_path), timeout=600,
                          env=_child_env(NUMBA_DISABLE_JIT=1,
                                         KELP_GENERATED_DIR=tmp_path / "gen_nojit"))
    assert proc.returncode == 0, proc.stderr[-3000:]
    data = C.inputs(5000)
    jit = _run(three, data)
    assert np.array_equal(_bits(np.load(target)), _bits(jit))


BACKEND_SCRIPT = '''\
import sys


def loaded():
    return sorted(m for m in sys.modules if m == "kelp.backends" or m.startswith("kelp.backends."))


import kelp.api.ops
import tests._physics_settling
import tests._physics_cases
print("BEFORE", loaded())
from kelp.api import KernelSpec
from kelp.backends.numba.driver_gen import SumDriver, SumLayout, bind_kernel
names = ("d_eq", "rho_p", "rho_w", "nu_w")
kernel = bind_kernel(KernelSpec("vertical_velocity", tests._physics_settling.settling_velocity,
                                names, ("dw",)), 40)
SumDriver([kernel], SumLayout(particle=names))
print("AFTER", loaded())
'''


def test_building_imports_the_backend(tmp_path):
    """In a fresh interpreter, ``kelp.api.ops`` and the physics modules load no
    ``kelp.backends`` module; building a driver (without calling it) loads
    ``ops_numba`` and ``driver_gen``.

    Mutant: the rendered source without its ``ops_numba`` import and
    ``driver_gen`` importing ``ops_numba`` only inside ``SumDriver.__call__``
    -> red (building no longer loads the compiled operations).
    """
    script = _write(tmp_path / "run_backend.py", BACKEND_SCRIPT)
    proc = subprocess.run([sys.executable, str(script)], capture_output=True, text=True,
                          cwd=str(tmp_path), timeout=600,
                          env=_child_env(KELP_GENERATED_DIR=tmp_path / "gen"))
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "BEFORE []" in proc.stdout, proc.stdout
    after = [ln for ln in proc.stdout.splitlines() if ln.startswith("AFTER")]
    assert after, proc.stdout
    assert "'kelp.backends.numba.ops_numba'" in after[0]
    assert "'kelp.backends.numba.driver_gen'" in after[0]
