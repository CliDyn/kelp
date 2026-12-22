"""Import boundaries between the packages of ``kelp``.

The layers of the package import each other in one direction only:

- ``kelp.api`` (the surface a physics module is written against) imports only
  itself, ``kelp.core.properties``, ``kelp.core.particles`` and
  ``kelp.numerics.rng``, and of the third-party packages only NumPy;
- ``kelp.core`` imports none of ``kelp.api``, ``kelp.engine``,
  ``kelp.writers``, ``kelp.tracking``, ``kelp.statistics``, ``kelp.readers``,
  ``kelp.modules`` (three lazy imports of ``core/config.py`` and the lazy
  registry import of ``load_config`` are the named exceptions);
- ``kelp.engine`` and ``kelp.numerics`` import none of ``kelp.statistics``,
  ``kelp.writers``, ``kelp.modules`` (and ``kelp.engine`` not
  ``kelp.tracking``);
- ``kelp.modules`` imports only ``kelp.api`` and itself, and NumPy.

The test parses every source file (no import is executed) and collects every
``import`` and ``from ... import`` statement: at module level, inside
functions and methods, in class bodies and in ``if TYPE_CHECKING:`` blocks.
Each edge carries the enclosing scope, so an exception is keyed by the file,
the enclosing function and the target, never by a line number.

Imports by string are not seen by this walker. The sites are:
``readers/__init__.py`` (``importlib.import_module`` of the reader modules),
``statistics/__init__.py`` (``import_module`` of the item modules) and
``engine/registry.py`` (the lazy loading of the built-in module table).
"""

from __future__ import annotations

import ast
import shutil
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
)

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
    rule forbids and no exception covers; stdlib = ``sys.stdlib_module_names``."""
    out: List[str] = []
    for edge in edges(root):
        if (edge.module, edge.scope, edge.target) in EXCEPTIONS:
            continue
        for rule in RULES:
            if _under(edge.module, rule.source) and _rule_violation(rule, edge):
                out.append(f"{rule.rule_id}: {edge.path}:{edge.lineno} ({edge.scope}) "
                           f"imports {edge.target}")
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

    Mutant: a rule dropped from ``RULES`` or a prefix dropped from a rule -> red.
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
    }
    assert len(RULES) == len(got)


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
