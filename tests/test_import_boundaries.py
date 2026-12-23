"""Import boundaries between the packages of ``kelp``.

The layers of the package import each other in one direction only:

- ``kelp.api`` (the surface a physics module is written against) imports only
  itself, ``kelp.core.properties``, ``kelp.core.particles`` and
  ``kelp.numerics.rng``, and of the third-party packages only NumPy;
- ``kelp.core`` imports none of ``kelp.api``, ``kelp.engine``,
  ``kelp.writers``, ``kelp.tracking``, ``kelp.statistics``, ``kelp.readers``,
  ``kelp.modules`` (four lazy imports of ``core/config.py`` and the lazy
  registry import of ``load_config`` are the named exceptions);
- ``kelp.engine`` and ``kelp.numerics`` import none of ``kelp.statistics``,
  ``kelp.writers``, ``kelp.modules`` (and ``kelp.engine`` not
  ``kelp.tracking``);
- ``kelp.modules`` imports only ``kelp.api`` and itself, and NumPy;
- ``kelp.api.ops`` (the scalar functions a module kernel is written with)
  imports only the standard library; the ``kelp.api`` rule binds it too, and
  the stricter of the two decides;
- ``kelp.backends`` (the compiled side of the module kernels) imports only
  ``kelp.api``, itself and ``kelp.numerics.diffusion``, and of the
  third-party packages only NumPy, Numba and llvmlite;
- ``kelp.backends`` is imported only by ``kelp.backends`` itself and by two
  engine modules (``IMPORTED_ONLY_BY``): ``kelp.engine.preflight`` (the folder
  of the compiled drivers that ``kelp info`` names) and ``kelp.engine.column``
  (the drivers of the vertical column step that a run builds). Both import it
  lazily, inside functions, so ``import kelp.engine.registry`` never loads it.
  ``kelp.tracking`` and ``kelp.cli.main`` never import ``kelp.backends``: a
  run builds its drivers through ``kelp.engine.column``, and ``kelp info``
  gets the driver folder through ``kelp.engine.preflight``.

At run time, a run and ``kelp info`` without module kernels and without a
running column step never load ``kelp.backends``: without modules, with
modules that declare properties only, and in a 3-D run with a module that
states a boundary outcome but brings no kernel and no vertical kick. Neither
do ``import kelp`` and ``import kelp.api``. Checked in a fresh interpreter,
since an import by string is invisible to the walker below.

The core knows no model by name: which words may appear where is in
``_word_violations``.

The test parses every source file (no import is executed) and collects every
``import`` and ``from ... import`` statement: at module level, inside
functions and methods, in class bodies and in ``if TYPE_CHECKING:`` blocks.
Each edge carries the enclosing scope, so an exception is keyed by the file,
the enclosing function and the target, never by a line number.

Imports by string are not seen by this walker. The sites are:
``readers/__init__.py`` (``importlib.import_module`` of the reader modules),
``readers/_declare.py`` (the declaration modules of the readers),
``statistics/__init__.py`` (``import_module`` of the item modules) and
``engine/registry.py`` (the lazy loading of the built-in module table).
"""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

import kelp

SRC = Path(kelp.__file__).resolve().parent


# ---------------------------------------------------------------------------
# The walker
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Edge:
    module: str          # importing module, e.g. "kelp.core.config"
    path: str            # "kelp/core/config.py"
    lineno: int
    scope: str           # "<module>", "<TYPE_CHECKING>", "load_config", "DataConfig.__post_init__"
    target: str          # absolute dotted name, e.g. "kelp.statistics.config"


def _module_name(root: Path, file: Path) -> Tuple[str, bool]:
    """Dotted module name of ``file`` (below ``root``) and whether it is a package."""
    rel = file.relative_to(root.parent).with_suffix("")
    parts = list(rel.parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    return ".".join(parts), is_package


def _is_module(root: Path, dotted: str) -> bool:
    """True when ``dotted`` names a module or package in the tree of ``root``."""
    parts = dotted.split(".")
    if parts[0] != root.name:
        return False
    base = root.parent.joinpath(*parts)
    return base.with_suffix(".py").is_file() or (base / "__init__.py").is_file()


def _is_type_checking(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    if isinstance(test, ast.Attribute):
        return test.attr == "TYPE_CHECKING"
    return False


class _ImportVisitor(ast.NodeVisitor):
    """Collects the imports of one file with the scope that encloses each."""

    def __init__(self, root: Path, module: str, package: str, path: str) -> None:
        self.root = root
        self.module = module
        self.package = package
        self.path = path
        self.stack: List[str] = []
        self.type_checking = 0
        self.edges: List[Edge] = []

    # scopes ---------------------------------------------------------------

    def _scope(self) -> str:
        if self.type_checking:
            return "<TYPE_CHECKING>"
        return ".".join(self.stack) if self.stack else "<module>"

    def _push(self, node) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_ClassDef = _push
    visit_FunctionDef = _push
    visit_AsyncFunctionDef = _push

    def visit_If(self, node: ast.If) -> None:
        if not _is_type_checking(node.test):
            self.generic_visit(node)
            return
        self.visit(node.test)
        self.type_checking += 1
        for stmt in node.body:
            self.visit(stmt)
        self.type_checking -= 1
        for stmt in node.orelse:
            self.visit(stmt)

    # imports --------------------------------------------------------------

    def _add(self, node: ast.stmt, target: str) -> None:
        self.edges.append(Edge(self.module, self.path, node.lineno, self._scope(), target))

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._add(node, alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.level:
            parts = self.package.split(".")
            up = node.level - 1
            if up >= len(parts):
                raise ValueError(f"{self.path}:{node.lineno}: relative import beyond the top package")
            base = ".".join(parts[: len(parts) - up])
            prefix = f"{base}.{node.module}" if node.module else base
        else:
            prefix = node.module or ""
        for alias in node.names:
            candidate = f"{prefix}.{alias.name}"
            if alias.name != "*" and _is_module(self.root, candidate):
                self._add(node, candidate)
            else:
                self._add(node, prefix)


def edges(root: Path) -> List[Edge]:
    """Every Import and ImportFrom of every .py file under ``root``.

    Module level, function level, class bodies and ``TYPE_CHECKING`` blocks
    alike. A recursive visitor keeps a scope stack: classes and functions push
    their name (joined with "." for the qualified scope, e.g.
    "DataConfig.__post_init__"); the body of an ``if TYPE_CHECKING:`` (or
    ``if typing.TYPE_CHECKING:``) is visited under the scope
    "<TYPE_CHECKING>"; otherwise the scope is "<module>". Relative imports are
    resolved against the module's package; ``from P import n`` gives the
    target ``P.n`` when ``P.n`` is a module or package under ``root``, else
    ``P``; ``import a.b`` gives ``a.b``. Imports by string are not seen (the
    sites are named in this file's docstring).
    """
    root = Path(root)
    out: List[Edge] = []
    for file in sorted(root.rglob("*.py")):
        if "__pycache__" in file.parts:
            continue
        module, is_package = _module_name(root, file)
        package = module if is_package else module.rpartition(".")[0]
        path = file.relative_to(root.parent).as_posix()
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=str(file))
        visitor = _ImportVisitor(root, module, package, path)
        visitor.visit(tree)
        out.extend(visitor.edges)
    return out


def _under(target: str, prefix: str) -> bool:
    """Dotted prefix match: ``target == prefix`` or ``target`` starts with ``prefix + "."``.

    So "kelp.engine" covers "kelp.engine.registry" and never "kelp.engineering".
    """
    return target == prefix or target.startswith(prefix + ".")


# ---------------------------------------------------------------------------
# The rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    rule_id: str
    source: str                                     # package prefix
    forbidden: Tuple[str, ...] = ()                 # kelp prefixes the source never imports
    only_kelp: Optional[Tuple[str, ...]] = None     # when set: the only kelp prefixes allowed
    third_party: Optional[Tuple[str, ...]] = None  # when set: the only non-stdlib, non-kelp names allowed


RULES = (
    Rule("api-imports-only-its-sources", "kelp.api",
         only_kelp=("kelp.api", "kelp.core.properties", "kelp.core.particles", "kelp.numerics.rng"),
         third_party=("numpy",)),
    Rule("core-below-everything", "kelp.core",
         forbidden=("kelp.api", "kelp.engine", "kelp.writers", "kelp.tracking", "kelp.statistics",
                    "kelp.readers", "kelp.modules")),
    Rule("engine-below-the-loop", "kelp.engine",
         forbidden=("kelp.tracking", "kelp.statistics", "kelp.writers", "kelp.modules")),
    Rule("numerics-below-the-loop", "kelp.numerics",
         forbidden=("kelp.statistics", "kelp.writers", "kelp.modules")),
    Rule("modules-import-only-the-api", "kelp.modules",
         only_kelp=("kelp.api", "kelp.modules"), third_party=("numpy",)),
    Rule("api-ops-imports-only-the-standard-library", "kelp.api.ops", only_kelp=(), third_party=()),
    Rule("api-seawater-imports-only-ops", "kelp.api.seawater", only_kelp=("kelp.api.ops",),
         third_party=()),
    Rule("backends-below-the-loop", "kelp.backends",
         only_kelp=("kelp.api", "kelp.backends", "kelp.numerics.diffusion"),
         third_party=("numpy", "numba", "llvmlite")),
)

#: target prefix -> the only module prefixes that may import it
#: (reported under ``IMPORTER_RULE_ID``)
IMPORTED_ONLY_BY: Dict[str, Tuple[str, ...]] = {
    "kelp.backends": ("kelp.backends", "kelp.engine.preflight", "kelp.engine.column")}
IMPORTER_RULE_ID = "backends-imported-only-by-the-drivers"

# (module, scope, target) -> where the import is (a comment for the reader; the key is the scope)
EXCEPTIONS: Dict[Tuple[str, str, str], str] = {
    ("kelp.core.config", "<TYPE_CHECKING>", "kelp.statistics.config"):
        "core/config.py, the annotation of AppConfig.statistics",
    ("kelp.core.config", "load_config", "kelp.statistics.config"):
        "core/config.py, load_config (the statistics section's parser)",
    ("kelp.core.config", "DataConfig.__post_init__", "kelp.readers.fesom14._timeaxis"):
        "core/config.py, DataConfig.__post_init__ (the record-time options)",
    ("kelp.core.config", "load_config", "kelp.engine.registry"):
        "core/config.py, load_config (the modules section)",
    ("kelp.core.config", "parse_aux_streams", "kelp.readers"):
        "core/config.py, parse_aux_streams (the reader name of a stream)",
    ("kelp.core.config", "_reader_declarations", "kelp.readers._declare"):
        "core/config.py, _reader_declarations (what the readers declare; imports no reader)",
    ("kelp.engine.streams", "planned_steps", "kelp.tracking"):
        "engine/streams.py, planned_steps (the loop's step clock, replayed for the streams)",
    ("kelp.numerics.integrators", "_run_generic", "kelp.backends.numba.rk_driver"):
        "numerics/integrators.py, _run_generic (a step with velocity terms: the generic RK driver)",
    ("kelp.backends.numba.rk_driver", "<module>", "kelp.numerics.integrators"):
        "backends/numba/rk_driver.py (the reference kernels' anchor, containment and runner checks)",
    ("kelp.backends.numba.rk_driver", "<module>", "kelp.numerics.interpolate"):
        "backends/numba/rk_driver.py (the interpolation cores of the twins)",
    ("kelp.backends.numba.rk_driver", "<module>", "kelp.numerics.vertical"):
        "backends/numba/rk_driver.py (the layer and w helpers of the 3-D twins)",
    ("kelp.backends.numba.rk_driver", "<module>", "kelp.numerics.ice_drift"):
        "backends/numba/rk_driver.py (the lock pass: the masked ice velocity at a stage)",
}


def _rule_violation(rule: Rule, edge: Edge) -> bool:
    if _under(edge.target, "kelp"):
        if any(_under(edge.target, p) for p in rule.forbidden):
            return True
        if rule.only_kelp is not None and not any(_under(edge.target, p) for p in rule.only_kelp):
            return True
        return False
    top = edge.target.split(".")[0]
    if top in sys.stdlib_module_names:
        return False
    return rule.third_party is not None and top not in rule.third_party


def violations(root: Path) -> List[str]:
    """"<rule_id>: kelp/x/y.py:<line> (<scope>) imports <target>" for every edge a
    rule forbids and no exception covers; stdlib = ``sys.stdlib_module_names``.

    Also "<IMPORTER_RULE_ID>: ..." for every edge whose target is under a key
    of ``IMPORTED_ONLY_BY`` and whose importing module is under none of the
    key's prefixes."""
    out: List[str] = []
    for edge in edges(root):
        if (edge.module, edge.scope, edge.target) in EXCEPTIONS:
            continue
        where = f"{edge.path}:{edge.lineno} ({edge.scope}) imports {edge.target}"
        for rule in RULES:
            if _under(edge.module, rule.source) and _rule_violation(rule, edge):
                out.append(f"{rule.rule_id}: {where}")
        for target, importers in IMPORTED_ONLY_BY.items():
            if _under(edge.target, target) and not any(_under(edge.module, p) for p in importers):
                out.append(f"{IMPORTER_RULE_ID}: {where}")
    return out


# ---------------------------------------------------------------------------
# The tree
# ---------------------------------------------------------------------------


def test_tree_respects_the_rules():
    """No import of the source tree breaks a rule outside the named exceptions.

    Red on any forbidden import added to the tree (see ``test_rule_mutants``).
    """
    assert violations(SRC) == []


def test_every_exception_is_used():
    """Each exception matches an import of the tree, at its scope.

    Mutant: the lazy registry import of ``load_config`` moved to module level
    -> this test and ``test_tree_respects_the_rules`` red.
    """
    keys = {(e.module, e.scope, e.target) for e in edges(SRC)}
    unused = [k for k in EXCEPTIONS if k not in keys]
    assert unused == []


def test_rules_cover_the_spec():
    """The rules and their prefixes are exactly the documented boundaries.

    Mutant: a rule dropped from ``RULES``, a prefix dropped from a rule or from
    ``IMPORTED_ONLY_BY`` -> red.
    """
    got = {r.rule_id: (r.source, r.forbidden, r.only_kelp, r.third_party) for r in RULES}
    assert got == {
        "api-imports-only-its-sources": (
            "kelp.api", (),
            ("kelp.api", "kelp.core.properties", "kelp.core.particles", "kelp.numerics.rng"),
            ("numpy",)),
        "core-below-everything": (
            "kelp.core",
            ("kelp.api", "kelp.engine", "kelp.writers", "kelp.tracking", "kelp.statistics",
             "kelp.readers", "kelp.modules"),
            None, None),
        "engine-below-the-loop": (
            "kelp.engine", ("kelp.tracking", "kelp.statistics", "kelp.writers", "kelp.modules"),
            None, None),
        "numerics-below-the-loop": (
            "kelp.numerics", ("kelp.statistics", "kelp.writers", "kelp.modules"), None, None),
        "modules-import-only-the-api": (
            "kelp.modules", (), ("kelp.api", "kelp.modules"), ("numpy",)),
        "api-ops-imports-only-the-standard-library": (
            "kelp.api.ops", (), (), ()),
        "api-seawater-imports-only-ops": (
            "kelp.api.seawater", (), ("kelp.api.ops",), ()),
        "backends-below-the-loop": (
            "kelp.backends", (), ("kelp.api", "kelp.backends", "kelp.numerics.diffusion"),
            ("numpy", "numba", "llvmlite")),
    }
    assert len(RULES) == len(got) == 8
    assert IMPORTED_ONLY_BY == {
        "kelp.backends": ("kelp.backends", "kelp.engine.preflight", "kelp.engine.column")}
    assert IMPORTER_RULE_ID == "backends-imported-only-by-the-drivers"


# ---------------------------------------------------------------------------
# The walker on a small tree
# ---------------------------------------------------------------------------


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_walker(tmp_path):
    """Relative imports, ``from . import x``, scopes of functions, methods and
    ``TYPE_CHECKING`` blocks, and the dotted prefix match.

    Mutants: a flat ``ast.walk`` (every scope "<module>") -> red; the prefix
    match without the dot -> red.
    """
    root = tmp_path / "pkg"
    _write(root / "__init__.py", "")
    _write(root / "a" / "__init__.py", "")
    _write(root / "a" / "y.py", "")
    _write(root / "b" / "__init__.py", "")
    _write(root / "b" / "c.py", "")
    _write(root / "a" / "x.py", "\n".join([
        "from typing import TYPE_CHECKING",
        "from .. import b",
        "from ..b import c",
        "import pkg.b.c as z",
        "from . import y",
        "from .y import name_in_y",
        "",
        "if TYPE_CHECKING:",
        "    from ..b.c import Thing",
        "",
        "def f():",
        "    from ..b import c",
        "",
        "class C:",
        "    def m(self):",
        "        import pkg.b",
        "",
    ]))
    got = sorted((e.target, e.scope, e.lineno) for e in edges(root) if e.module == "pkg.a.x")
    assert got == sorted([
        ("typing", "<module>", 1),
        ("pkg.b", "<module>", 2),
        ("pkg.b.c", "<module>", 3),
        ("pkg.b.c", "<module>", 4),
        ("pkg.a.y", "<module>", 5),
        ("pkg.a.y", "<module>", 6),
        ("pkg.b.c", "<TYPE_CHECKING>", 9),
        ("pkg.b.c", "f", 12),
        ("pkg.b", "C.m", 16),
    ])
    assert {e.path for e in edges(root) if e.module == "pkg.a.x"} == {"pkg/a/x.py"}

    assert _under("kelp.engine.registry", "kelp.engine")
    assert _under("kelp.engine", "kelp.engine")
    assert not _under("kelp.engineering", "kelp.engine")
    assert not _under("kelp", "kelp.engine")


# ---------------------------------------------------------------------------
# One mutant per rule, on a copy of the tree
# ---------------------------------------------------------------------------


def _append(path: Path, text: str, import_offset: int = 0) -> int:
    """Append ``text`` to ``path``; return the line of its line ``import_offset``."""
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if old and not old.endswith("\n"):
        old += "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(old + "\n" + text + "\n", encoding="utf-8")
    return old.count("\n") + 2 + import_offset


#: the stub files of a ``kelp.backends`` package, written into a copy of the tree by the rule cases
_BACKENDS_STUB = {"backends/__init__.py": "", "backends/numba/__init__.py": "",
                  "backends/numba/x.py": ""}

# (case id, file, appended text, line offset of the import, rule id, scope, target, new files)
MUTANTS = [
    ("api-kelp", "api/specs.py", "import kelp.tracking", 0,
     "api-imports-only-its-sources", "<module>", "kelp.tracking", {}),
    ("api-third-party", "api/module.py", "import scipy", 0,
     "api-imports-only-its-sources", "<module>", "scipy", {}),
    ("core-function-level", "core/mesh.py", "def _f():\n    from ..engine import registry", 1,
     "core-below-everything", "_f", "kelp.engine.registry", {}),
    ("core-exception-is-scoped", "core/config.py", "from ..statistics.config import parse_statistics", 0,
     "core-below-everything", "<module>", "kelp.statistics.config", {}),
    ("core-type-checking", "core/particles.py",
     "if TYPE_CHECKING:\n    from ..tracking import run_tracking", 1,
     "core-below-everything", "<TYPE_CHECKING>", "kelp.tracking", {}),
    ("engine", "engine/registry.py", "def _f():\n    from ..tracking import run_tracking", 1,
     "engine-below-the-loop", "_f", "kelp.tracking", {}),
    ("numerics", "numerics/rng.py", "from ..writers import TrajectoryWriter", 0,
     "numerics-below-the-loop", "<module>", "kelp.writers", {}),
    ("modules", "modules/probe.py", "from kelp.core.mesh import Mesh", 0,
     "modules-import-only-the-api", "<module>", "kelp.core.mesh",
     {"modules/__init__.py": "", "modules/ok.py": "import numpy as np\nfrom kelp.api import PropertySpec\n"}),
    ("walker-relative-package", "core/io.py", "from .. import tracking", 0,
     "core-below-everything", "<module>", "kelp.tracking", {}),
    ("ops-kelp", "api/ops.py", "from . import specs", 0,
     "api-ops-imports-only-the-standard-library", "<module>", "kelp.api.specs",
     {"api/ops.py": "import math\n"}),
    ("ops-third-party", "api/ops.py", "import numpy", 0,
     "api-ops-imports-only-the-standard-library", "<module>", "numpy",
     {"api/ops.py": "import math\n"}),
    ("backends-third-party", "backends/numba/x.py", "import scipy", 0,
     "backends-below-the-loop", "<module>", "scipy", _BACKENDS_STUB),
    ("backends-kelp", "backends/numba/x.py", "from kelp.tracking import run_tracking", 0,
     "backends-below-the-loop", "<module>", "kelp.tracking", _BACKENDS_STUB),
    ("backends-importer", "tracking.py", "def _f():\n    from .backends.numba import driver_gen", 1,
     IMPORTER_RULE_ID, "_f", "kelp.backends.numba.driver_gen",
     {**_BACKENDS_STUB, "backends/numba/driver_gen.py": ""}),
    ("backends-importer-tracking-module-level", "tracking.py", "import kelp.backends", 0,
     IMPORTER_RULE_ID, "<module>", "kelp.backends", _BACKENDS_STUB),
    ("backends-importer-registry", "engine/registry.py",
     "def _f():\n    from ..backends.numba import driver_gen", 1,
     IMPORTER_RULE_ID, "_f", "kelp.backends.numba.driver_gen",
     {**_BACKENDS_STUB, "backends/numba/driver_gen.py": ""}),
    ("backends-importer-engine-sibling", "engine/status.py", "import kelp.backends", 0,
     IMPORTER_RULE_ID, "<module>", "kelp.backends", _BACKENDS_STUB),
    ("backends-importer-cli", "cli/main.py",
     "def _f():\n    from ..backends.numba import driver_gen", 1,
     IMPORTER_RULE_ID, "_f", "kelp.backends.numba.driver_gen",
     {**_BACKENDS_STUB, "backends/numba/driver_gen.py": ""}),
]


@pytest.fixture
def tree_copy(tmp_path):
    dst = tmp_path / "kelp"
    shutil.copytree(SRC, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    return dst


@pytest.mark.parametrize("case", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_rule_mutants(tree_copy, case):
    """One appended import breaks exactly one rule, named with its file, line,
    scope and target (exactly one string: the rest of the copy stays clean)."""
    _, rel, text, offset, rule_id, scope, target, new_files = case
    for name, content in new_files.items():
        _write(tree_copy / name, content)
    line = _append(tree_copy / rel, text, offset)
    assert violations(tree_copy) == [f"{rule_id}: kelp/{rel}:{line} ({scope}) imports {target}"]


def test_modules_positive_control(tree_copy):
    """A module package importing only ``kelp.api`` and NumPy breaks no rule."""
    _write(tree_copy / "modules" / "__init__.py", "")
    _write(tree_copy / "modules" / "ok.py",
           "import numpy as np\nfrom kelp.api import PropertySpec\nfrom . import other\n")
    _write(tree_copy / "modules" / "other.py", "import math\n")
    assert violations(tree_copy) == []


def test_backends_positive_control(tree_copy):
    """A backend importing NumPy, Numba, llvmlite, ``kelp.api.ops``,
    ``kelp.numerics.diffusion`` and itself, and an ``api/ops.py`` importing
    ``math`` and ``typing``, break no rule.

    Mutant: ``kelp.numerics.diffusion`` dropped from the backend rule -> red.
    """
    for name, content in _BACKENDS_STUB.items():
        _write(tree_copy / name, content)
    _write(tree_copy / "backends" / "numba" / "y.py", "")
    _write(tree_copy / "backends" / "numba" / "x.py", "\n".join([
        "import numba",
        "import llvmlite.ir",
        "import numpy as np",
        "import kelp.api.ops",
        "from kelp.api import ops",
        "from kelp.numerics import diffusion",
        "import kelp.numerics.diffusion",
        "from . import y",
        "",
    ]))
    _write(tree_copy / "api" / "ops.py", "import math\nfrom typing import Tuple\n")
    assert violations(tree_copy) == []


def test_engine_importers_positive_control(tree_copy):
    """The two engine modules that build and describe the compiled code,
    ``kelp.engine.preflight`` and ``kelp.engine.column``, may import
    ``kelp.backends`` (lazily, inside a function), and break no rule.

    Mutant: either module dropped from ``IMPORTED_ONLY_BY["kelp.backends"]``
    -> red (importer rule); the other engine modules, ``kelp.tracking`` and
    ``kelp.cli.main`` stay refused (``test_rule_mutants``).
    """
    for name, content in {**_BACKENDS_STUB, "backends/numba/driver_gen.py": ""}.items():
        _write(tree_copy / name, content)
    _write(tree_copy / "engine" / "preflight.py",
           "def resolve_generated_dir(*args):\n"
           "    from ..backends.numba.driver_gen import resolve_generated_dir\n"
           "    return resolve_generated_dir(*args)\n")
    _write(tree_copy / "engine" / "column.py",
           "def build_drivers(*args):\n"
           "    from kelp.backends.numba import driver_gen\n"
           "    import kelp.backends\n"
           "    return driver_gen, kelp.backends\n")
    assert violations(tree_copy) == []


# ---------------------------------------------------------------------------
# At run time, in a fresh interpreter
# ---------------------------------------------------------------------------


REPO = Path(__file__).resolve().parents[1]

_BACKENDS_LOADED = ("sorted(m for m in sys.modules "
                    "if m == 'kelp.backends' or m.startswith('kelp.backends.'))")


def _fresh_python(code: str) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter from the repository root, with no
    bytecode written. The child uses this process's Numba cache folder: this
    process waits for it, so no two processes compile into that folder at once,
    and the kernels this process already compiled are loaded, not rebuilt."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path), "PYTHONDONTWRITEBYTECODE": "1"}
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          cwd=str(REPO), env=env)


@pytest.mark.parametrize("modules", ["no_modules", "probe"])
def test_runs_and_info_never_import_the_backends(tmp_path, modules):
    """``kelp info``, ``kelp run`` and ``kelp info`` again on a small 2-D case,
    without modules and with a module that declares properties only, leave
    every ``kelp.backends`` module unimported.

    Mutants: a stub ``kelp/backends/__init__.py`` loaded with
    ``importlib.import_module("kelp.backends")`` inside
    ``tracking.run_tracking`` (an import by string the walker cannot see)
    -> red for both parameters; the same inside the ``info`` branch of
    ``cli.main`` -> red.
    """
    from tests import _stats_synth as synth
    from tests._module_probe import register_probe_code, with_modules

    cfg = synth.case_2d_yaml(tmp_path, ext=".nc", n_steps=4, integrator="rk2",
                             temporal_interp=True)
    head = ""
    if modules == "probe":
        with_modules(cfg, {"probe": {}})
        head = register_probe_code()
    code = (head
            + "import sys\n"
              "from kelp.cli.main import main\n"
              f"rc = [main(['info', {str(cfg)!r}]), main(['run', {str(cfg)!r}]), "
              f"main(['info', {str(cfg)!r}])]\n"
              f"print('RC', *rc, 'BACKENDS', {_BACKENDS_LOADED})\n")
    out = _fresh_python(code)
    assert out.returncode == 0, out.stderr
    assert "RC 0 0 0 BACKENDS []" in out.stdout, (out.stdout[-2000:], out.stderr[-2000:])
    assert (tmp_path / "out.nc").exists()


def _outcomes_3d_case(tmp_path) -> Path:
    """A 3-D z-level run on the synthetic FESOM2 node case (no diffusion, so
    no vertical kick) with the module ``outcomes`` of ``tests/_module_probe.py``
    set to ``surface: to_surfaced``: a module that states a boundary outcome
    and brings no kernel."""
    from tests._gen_golden_stores import _ZMODE, _ZNUM, _deep, _yaml3d, _zlevel_files
    mesh, data = _zlevel_files(tmp_path, depth=_deep, eta=[0.0] * 6, n_time=6)
    return _yaml3d(tmp_path, mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
                   seeds=[(4.6, 4.8, 0.5), (5.2, 5.1, 30.0), (4.9, 5.3, 45.0)],
                   mode=_ZMODE, numerics={**_ZNUM, "integrator": "rk2"},
                   time_={"start_time_idx": 0, "n_steps": 4},
                   modules={"outcomes": {"surface": "to_surfaced"}}, output="out.nc")


def test_3d_outcome_run_and_info_never_import_the_backends(tmp_path):
    """``kelp info``, ``run_tracking`` and ``kelp info`` again on a 3-D run
    whose one module states a boundary outcome (``surface: to_surfaced``)
    and brings no kernel, without diffusion, leave every ``kelp.backends``
    module unimported: the vertical column step is active there but has no
    work, so no driver is built and ``kelp info`` names no driver folder.

    Mutants: the column driver built whenever the column step is active (not
    only when it runs) -> red; ``kelp info`` resolving the driver folder for
    a run that builds no driver -> red. Each is stood in for by
    ``importlib.import_module("kelp.backends.numba.driver_gen")`` in a 3-D
    run with modules, inside ``tracking.run_tracking`` or inside the
    ``info`` branch of ``cli.main`` (an import by string the walker cannot
    see): red here, while ``test_runs_and_info_never_import_the_backends``
    (2-D) stays green.
    """
    cfg = _outcomes_3d_case(tmp_path)
    code = ("import sys\n"
            "from kelp.engine.registry import register_module\n"
            "from tests._module_probe import Outcomes\n"
            "register_module(Outcomes)\n"
            "from kelp.cli.main import main\n"
            "from kelp.core.config import load_config\n"
            "from kelp.tracking import run_tracking\n"
            f"rc = [main(['info', {str(cfg)!r}])]\n"
            f"run_tracking(load_config({str(cfg)!r}))\n"
            f"rc.append(main(['info', {str(cfg)!r}]))\n"
            f"print('RC', *rc, 'BACKENDS', {_BACKENDS_LOADED})\n")
    out = _fresh_python(code)
    assert out.returncode == 0, out.stderr
    assert "RC 0 0 BACKENDS []" in out.stdout, (out.stdout[-2000:], out.stderr[-2000:])
    import netCDF4
    with netCDF4.Dataset(str(tmp_path / "out.nc")) as ds:
        assert ds.getncattr("modules") == "outcomes:1.0"
        assert ds["z"].shape[0] == 3


def test_column_run_imports_the_drivers(tmp_path):
    """The positive direction: a 3-D run with ``sinker`` (an init kernel and
    a vertical velocity term) imports ``kelp.backends.numba.hook_drivers``
    (through ``kelp.engine.column``), while ``kelp.tracking`` and
    ``kelp.cli.main`` import no ``kelp.backends`` module themselves (the
    importer rule, checked on the tree by ``test_tree_respects_the_rules``).

    Mutant: the drivers never built (``build_drivers`` returning None) ->
    red (the run refuses: a column step without its driver folder) or, with
    the steps skipped as well, no ``hook_drivers`` in ``sys.modules``."""
    from tests._column_runs import config, zlevel_case
    mesh, data = zlevel_case(tmp_path / "data")
    cfg = config(tmp_path / "run", mesh, data, integrator="euler", n_steps=2,
                 modules={"sinker": {}})
    code = ("import os, sys\n"
            f"os.environ['KELP_GENERATED_DIR'] = {str(tmp_path / 'gen')!r}\n"
            "from kelp.engine.registry import register_module\n"
            "from tests._module_column import Sinker\n"
            "register_module(Sinker)\n"
            "from kelp.core.config import load_config\n"
            "from kelp.tracking import run_tracking\n"
            f"run_tracking(load_config({str(cfg)!r}))\n"
            f"print('BACKENDS', {_BACKENDS_LOADED})\n")
    out = _fresh_python(code)
    assert out.returncode == 0, out.stderr[-3000:]
    assert "'kelp.backends.numba.hook_drivers'" in out.stdout, out.stdout[-2000:]
    importers = {e.module for e in edges(SRC) if _under(e.target, "kelp.backends")}
    assert not importers & {"kelp.tracking", "kelp.cli.main", "kelp.cli"}, importers


def test_import_kelp_loads_no_backend():
    """``import kelp, kelp.api, kelp.core.config`` leaves every
    ``kelp.backends`` module unimported.

    Mutant: a stub ``kelp/backends/__init__.py`` imported from
    ``kelp/__init__.py`` -> red.
    """
    code = ("import sys\n"
            "import kelp, kelp.api, kelp.core.config\n"
            f"print('BACKENDS', {_BACKENDS_LOADED})\n")
    out = _fresh_python(code)
    assert out.returncode == 0, out.stderr
    assert "BACKENDS []" in out.stdout, (out.stdout, out.stderr)


# ---------------------------------------------------------------------------
# The stream files: what each may import
# ---------------------------------------------------------------------------

#: module -> (allowed kelp prefixes, allowed third-party names, {(scope, target)} allowed beyond them)
STREAM_FILES: Dict[str, Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[Tuple[str, str], ...]]] = {
    "kelp.numerics.stream_sampling": (("kelp.core.rotation",), ("numpy", "numba"),
                                      (("sample_primary", "kelp.core.io"),
                                       ("sample_primary", "kelp.core.mesh"),
                                       ("sample_primary", "kelp.core.particles"),
                                       ("sample_primary", "kelp.numerics.sampling"),
                                       ("sample_primary", "kelp.numerics.side_velocity"))),
    "kelp.readers.cf_latlon": (("kelp.readers",), ("numpy", "xarray"),
                               (("_open_raw", "fsspec"),)),
    "kelp.readers.streams": (("kelp.readers.fesom14._timeaxis",), ("cftime", "numpy", "xarray"),
                             (("<TYPE_CHECKING>", "kelp.core.config"),)),
}


def _stream_file_violations(root: Path) -> List[str]:
    out = []
    for e in edges(root):
        if e.module not in STREAM_FILES:
            continue
        kelp_ok, third_ok, extra = STREAM_FILES[e.module]
        if (e.scope, e.target) in extra:
            continue
        if _under(e.target, "kelp"):
            ok = any(_under(e.target, p) for p in kelp_ok)
        else:
            top = e.target.split(".")[0]
            ok = top in sys.stdlib_module_names or top in third_ok
        if not ok:
            out.append(f"{e.path}:{e.lineno} ({e.scope}) imports {e.target}")
    return out


def test_stream_files_import_only_their_sources():
    """The stream sampler imports NumPy, Numba and the rotation primitives
    only (``sample_primary``, the samples of the run's own scalars, lazily the
    mesh search, the state, the payload and the two scalar samplers, of nodes and of cells); the
    latitude-longitude reader NumPy, xarray and the reader package (fsspec lazily, for a
    kerchunk reference); the stream combine the record-time resolver, cftime, NumPy and
    xarray.

    Mutant: ``import scipy`` (or ``from kelp.tracking import ...``) in one of
    the three files -> red.
    """
    assert set(STREAM_FILES) <= {e.module for e in edges(SRC)}
    assert _stream_file_violations(SRC) == []


def test_stream_files_rule_mutant(tree_copy):
    """A forbidden import added to the stream sampler is reported."""
    line = _append(tree_copy / "numerics" / "stream_sampling.py", "import scipy")
    assert _stream_file_violations(tree_copy) == [
        f"kelp/numerics/stream_sampling.py:{line} (<module>) imports scipy"]


# ---------------------------------------------------------------------------
# The words: a model's name stays with its reader
# ---------------------------------------------------------------------------

#: readers whose names the core may still hold
_NAMED_IN_THE_CORE = {"fesomc", "fesom2", "fesom14", "healpix", "cf_latlon"}

#: a module that names published laws after the iceberg code of an ocean model
#: (``basal_law: nemo``): the word is free there, the options of the reader are not
_LAWS_OF_NEMO = "modules/iceberg.py"


def _word_violations(src: Path, utils: Path) -> List[str]:
    """"<file>:<line>: <word>" for every line (code, comments, docstrings and
    documents) and "<file>: <word>" for every file name that breaks a rule:

    - the name of a reader outside ``_NAMED_IN_THE_CORE`` is found in the source
      tree only under ``readers/``; ``nemo`` only under ``readers/nemo/`` and once
      in the reader table of ``readers/__init__.py``, and in no tool but the one
      that fetches its test data; ``_LAWS_OF_NEMO`` names laws, never the reader's
      options;
    - ``mesh.reader_data`` is read only under ``readers/``.
    """
    from kelp.readers import _KNOWN_READERS

    names = set(_KNOWN_READERS) - _NAMED_IN_THE_CORE
    assert "nemo" in names
    out: List[str] = []

    def look(file: Path, where: str, words) -> None:
        out.extend(f"{where}: {w}" for w in words if w in where.lower())
        for n, line in enumerate(file.read_text(encoding="utf-8").lower().splitlines(), 1):
            out.extend(f"{where}:{n}: {w}" for w in words if w in line)

    for file in sorted(p for p in src.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        rel = file.relative_to(src).as_posix()
        if not rel.startswith("readers/"):
            words = sorted(names) + [".reader_data", '"reader_data"']
            if rel == _LAWS_OF_NEMO:
                words = [w for w in words if w != "nemo"] + ["nemo_grid", "nemo_cgrid",
                                                             "nemo_partial_cells"]
            look(file, rel, words)
        elif not rel.startswith("readers/nemo/"):
            look(file, rel, ["nemo"])
    for file in sorted(utils.glob("*.py")):
        if file.name != "fetch_nemo_test_data.py":
            look(file, f"utils/{file.name}", ["nemo"])
    row = [v for v in out if v.startswith("readers/__init__.py:")]
    if len(row) == 1:                       # the one row of the reader table
        n = int(row[0].split(":")[1])
        line = (src / "readers" / "__init__.py").read_text(encoding="utf-8").splitlines()[n - 1]
        if line.strip().startswith('"nemo": ("'):
            out.remove(row[0])
    return out


def test_a_model_name_stays_with_its_reader():
    assert _word_violations(SRC, REPO / "utils") == []


def test_word_mutants(tree_copy, tmp_path, monkeypatch):
    """Every planted word is reported with its file and line, and nothing else; a
    row added to the reader table keeps its name out of the core at once."""
    from kelp import readers
    monkeypatch.setitem(readers._KNOWN_READERS, "zzmodel", ".zzmodel")
    utils = tmp_path / "utils"
    shutil.copytree(REPO / "utils", utils, ignore=shutil.ignore_patterns("__pycache__"))
    want = ["numerics/nemo_cgrid.py: nemo"]                     # the name of a file
    _write(tree_copy / "numerics" / "nemo_cgrid.py", "")
    for rel, text, word in [
            ("tracking.py", "# as NEMO writes it", "nemo"),
            ("core/config.py", "nemo_grid = 1", "nemo"),
            ("visualization/README.md", "A Nemo grid.", "nemo"),
            ("readers/structured.py", "# NEMO first", "nemo"),
            ("readers/__init__.py", "# nemo", "nemo"),
            ("resume.py", "x = mesh.reader_data.layout", ".reader_data"),
            ("cli/main.py", 'x = getattr(mesh, "reader_data")', '"reader_data"'),
            ("engine/capabilities.py", 'if mesh == "ZZmodel": pass', "zzmodel"),
            (_LAWS_OF_NEMO, 'if mesh == "ZZmodel": pass', "zzmodel"),
            (_LAWS_OF_NEMO, "x = options['nemo_grid']", "nemo_grid"),
            ("modules/buoyancy.py", "# the law of NEMO", "nemo"),
            ("utils/sort_seeds.py", "# NEMO", "nemo")]:
        line = _append((tmp_path if rel.startswith("utils/") else tree_copy) / rel, text)
        want.append(f"{rel}:{line}: {word}")
    _append(tree_copy / "readers" / "_sides.py", "# zzmodel")       # a reader may name another
    # with a second mention the row of the table is listed too
    found = _word_violations(tree_copy, utils)
    row = [v for v in found if v not in want]
    assert len(row) == 1 and row[0].startswith("readers/__init__.py:"), row
    assert sorted(found) == sorted(want + row)
