"""The rules for module kernel functions, checked on their source.

A physics module writes its kernels as plain top-level Python functions that
the compiled driver calls once per particle.  The rules keep such a function
a pure scalar formula that the Python reference and the compiled code
evaluate alike:

1. **ops only** -- the only calls are ``ops.<name>`` with a name of
   ``kelp.api.ops.KERNEL_NAMES``, a top-level function of the same module (a
   helper), ``seawater.<name>`` with a name of
   ``kelp.api.seawater.KERNEL_NAMES`` and ``range`` as the iterable of a
   ``for``; the only attribute loads are ``ops.<name>`` and
   ``seawater.<name>`` with a name of ``seawater.KERNEL_CONSTANTS``; the
   operators are ``+ - * /``, unary ``-`` and
   ``+``, single comparisons, ``&`` and ``|`` (no ``**``, ``//``, ``%``,
   ``@``, ``~``, shifts, ``^``, ``is``, ``in``); the module's ``ops`` is
   ``kelp.api.ops`` itself (``from kelp.api import ops`` or
   ``import kelp.api.ops as ops``) and its ``seawater`` is
   ``kelp.api.seawater`` in the same way.
2. **no Python control flow on values** -- no ``if``, conditional
   expression, ``while``, ``try``, ``match``, ``and``, ``or``, ``not``,
   chained comparison, ``assert``, ``raise``, ``break``, ``continue``, and a
   ``return`` only as the last statement of the function body.  A value
   choice is ``ops.select``.
3. **finite select branches** -- both value branches of every
   ``ops.select`` are finite.  This cannot be read from the source: it is
   checked on each kernel's Python reference over a table of inputs with
   edge values (``RULE3_INPUTS``), with ``ops.select`` replaced by a version
   that asserts it.  A domain error in an unselected branch raises in the
   Python reference before ``select`` is reached, which fails as well.
   A ``post_step``, ``update_state`` or ``post_resolve`` kernel that writes an integer property
   returns, for that output, an integral value inside the dtype's range on every row
   (``check_integer_outputs``; the driver casts it to the property's dtype as
   it casts the status and reason codes); its mask outputs are finite (the
   check above).
4. **loops** -- ``for <name> in range(c)`` or ``range(c1, c2)`` with each
   bound an int literal or a module int constant, no ``for ... else``; a
   loop with bounds that are values is ``ops.fori_loop`` whose body is the
   name of a helper with two positional parameters.
5. **no allocation, I/O or global state** -- no list, dict or set display,
   comprehension, generator, lambda, ``*`` or ``**`` unpacking, f-string,
   string or bytes constant (a docstring excepted), store into a subscript
   or an attribute, ``global``, ``nonlocal``, ``del``, ``with``, ``import``,
   nested ``def`` or ``class``, ``yield``, ``await``, ``:=``, decorator,
   default argument, ``*args``, ``**kwargs``, keyword-only parameter,
   keyword argument in a call; a subscript only with an int literal index
   (a tuple element); a name load only of a parameter, a local, ``ops``,
   ``seawater``, a helper or a module constant whose value is an ``int``,
   ``float`` or ``bool`` assigned at module level from literals and other
   such constants (unary ``+``/``-`` and binary arithmetic, ``**``
   included: it is evaluated once by Python at import).

What is checked: the functions of the module constant ``KERNEL_FUNCTIONS``
(every function a ``KernelSpec`` of the module may hold) and, recursively,
every same-module top-level function they reach by name.  The rest of a
module file (its Module class, parsing code) is not checked.

Every physics module is enrolled in ``PHYSICS_MODULES``;
``test_every_kernel_file_is_enrolled`` refuses a file under
``src/kelp/modules`` that declares kernels without being enrolled.

A finding reads ``"<file>:<line> <function>: rule <n>: <construct>"``.
"""
from __future__ import annotations

import ast
import importlib
import re
import importlib.util
import inspect
import math
import shutil
import textwrap
import types
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Sequence, Set, Tuple

import numpy as np
import pytest

from kelp.api import ops as kelp_ops
from kelp.api import seawater as kelp_seawater
from kelp.modules import iceberg as iceberg_kernels
from kelp.modules import oil as oil_kernels
from tests import _seawater_reference as seawater_reference

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"

PHYSICS_MODULES = ("tests._physics_settling", "tests._physics_drag", "tests._physics_column",
                   "tests._physics_post", "kelp.api.seawater", "kelp.modules.buoyancy", "kelp.modules.dvm",
                   "kelp.modules.sea_ice", "kelp.modules.windage",
                   "kelp.modules.stokes", "kelp.modules.bgc_traits", "kelp.modules.oil",
                   "kelp.modules.biofouling",
                   "kelp.modules.regulated_sinking", "kelp.modules.iceberg", "kelp.modules.tides")

# ---------------------------------------------------------------------------
# The checker
# ---------------------------------------------------------------------------

_ALLOWED_BINOPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.BitAnd: "&", ast.BitOr: "|"}
_REFUSED_BINOPS = {ast.Pow: "**", ast.FloorDiv: "//", ast.Mod: "%", ast.MatMult: "@", ast.LShift: "<<",
                   ast.RShift: ">>", ast.BitXor: "^"}
_REFUSED_COMPARE = {ast.Is: "is", ast.IsNot: "is not", ast.In: "in", ast.NotIn: "not in"}

# Statements refused outright: node type -> (rule, construct).  Their bodies
# are still checked.
_REFUSED_STATEMENTS: Dict[type, Tuple[int, str]] = {
    ast.If: (2, "if statement"),
    ast.While: (2, "while loop"),
    ast.Try: (2, "try statement"),
    ast.Match: (2, "match statement"),
    ast.Assert: (2, "assert"),
    ast.Raise: (2, "raise"),
    ast.Break: (2, "break"),
    ast.Continue: (2, "continue"),
    ast.AsyncFor: (4, "async for"),
    ast.Global: (5, "global"),
    ast.Nonlocal: (5, "nonlocal"),
    ast.Delete: (5, "del"),
    ast.With: (5, "with"),
    ast.AsyncWith: (5, "async with"),
    ast.Import: (5, "import inside a function"),
    ast.ImportFrom: (5, "import inside a function"),
    ast.FunctionDef: (5, "nested def"),
    ast.AsyncFunctionDef: (5, "nested def"),
    ast.ClassDef: (5, "nested class"),
}
if hasattr(ast, "TryStar"):  # Python >= 3.11
    _REFUSED_STATEMENTS[ast.TryStar] = (2, "try statement")

# Expressions refused outright: node type -> (rule, construct).  Their parts
# are not checked further (one finding per construct).
_REFUSED_EXPRESSIONS: Dict[type, Tuple[int, str]] = {
    ast.IfExp: (2, "conditional expression"),
    ast.List: (5, "list display"),
    ast.Dict: (5, "dict display"),
    ast.Set: (5, "set display"),
    ast.ListComp: (5, "comprehension"),
    ast.SetComp: (5, "comprehension"),
    ast.DictComp: (5, "comprehension"),
    ast.GeneratorExp: (5, "generator expression"),
    ast.Lambda: (5, "lambda"),
    ast.JoinedStr: (5, "f-string"),
    ast.NamedExpr: (5, "assignment expression :="),
    ast.Await: (5, "await"),
    ast.Yield: (5, "yield"),
    ast.YieldFrom: (5, "yield"),
    ast.Starred: (5, "* unpacking"),
    ast.Slice: (5, "slice"),
}

_CONSTANT_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
_CONSTANT_TYPES = (int, float, bool)


def _display_path(path: str) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _other_module_bindings(stmt: ast.stmt) -> Set[str]:
    """The module names a top-level statement binds other than by a plain
    assignment: stores, imports, ``def`` and ``class`` names, and the names a
    ``global`` inside a function or class body rebinds.  The local names of a
    function or class body, a comprehension or a lambda are of its own scope
    and do not count."""
    names: Set[str] = set()
    stack: List[ast.AST] = [stmt]
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
            names.update(n for g in ast.walk(node) if isinstance(g, ast.Global) for n in g.names)
            continue
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)):
            continue  # targets and parameters of their own scope
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.add(node.id)
        elif isinstance(node, ast.alias):
            names.add((node.asname or node.name).split(".")[0])
        stack.extend(ast.iter_child_nodes(node))
    return names


def _module_bound_names(tree: ast.Module) -> Set[str]:
    """Every name a top-level statement binds in the module's scope."""
    names: Set[str] = set()
    for stmt in tree.body:
        names.update(_other_module_bindings(stmt))
    return names


def _module_constants(tree: ast.Module, namespace: Mapping[str, Any]) -> Dict[str, Any]:
    """The module constants a kernel may load: name -> value.

    A constant is a name whose value in ``namespace`` is an ``int``,
    ``float`` or ``bool`` and whose every module-level binding is an
    assignment built from literals and other such constants with unary
    ``+``/``-`` and binary arithmetic."""
    assigned: Dict[str, List[ast.expr]] = {}
    other: Set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assigned.setdefault(target.id, []).append(stmt.value)
                else:
                    other.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            assigned.setdefault(stmt.target.id, []).append(stmt.value)
        else:
            other.update(_other_module_bindings(stmt))

    memo: Dict[str, bool] = {}

    def is_constant(name: str, stack: FrozenSet[str]) -> bool:
        if name in memo:
            return memo[name]
        if name in stack or name not in assigned or name in other:
            return False
        if type(namespace.get(name)) not in _CONSTANT_TYPES:
            ok = False
        else:
            ok = all(expression(v, stack | {name}) for v in assigned[name])
        memo[name] = ok
        return ok

    def expression(node: ast.expr, stack: FrozenSet[str]) -> bool:
        if isinstance(node, ast.Constant):
            return type(node.value) in _CONSTANT_TYPES
        if isinstance(node, ast.Name):
            return is_constant(node.id, stack)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return expression(node.operand, stack)
        if isinstance(node, ast.BinOp) and isinstance(node.op, _CONSTANT_BINOPS):
            return expression(node.left, stack) and expression(node.right, stack)
        return False

    return {name: namespace[name] for name in assigned if is_constant(name, frozenset())}


def _parameters(fdef: ast.FunctionDef) -> List[str]:
    a = fdef.args
    names = [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]
    names += [p.arg for p in (a.vararg, a.kwarg) if p is not None]
    return names


def _own_nodes(fdef: ast.FunctionDef):
    """The nodes of a function's body, not entering nested functions, classes or lambdas."""
    stack = list(fdef.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def _binding_line(tree: ast.Module, name: str) -> int:
    """The line of the last module-level statement that binds ``name`` (``ops`` or ``seawater``)."""
    line = 1
    for stmt in tree.body:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound == name:
                    line = stmt.lineno
        elif isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            if any(isinstance(n, ast.Name) and n.id == name for t in targets for n in ast.walk(t)):
                line = stmt.lineno
    return line


class _Context:
    """What the checks of one source share."""

    def __init__(self, filename: str, tree: ast.Module, namespace: Mapping[str, Any]) -> None:
        self.filename = filename
        self.functions: Dict[str, ast.FunctionDef] = {
            s.name: s for s in tree.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.constants = _module_constants(tree, namespace)
        #: the module binds ``range`` itself: a loop header needs the builtin
        self.range_shadowed = ("range" in namespace or "range" in self.functions
                               or "range" in _module_bound_names(tree))
        self.findings: List[str] = []
        self.queue: List[str] = []
        self.checked: List[str] = []
        self.ops_used = False
        self.seawater_used = False

    def report(self, line: int, function: str, rule: int, construct: str) -> None:
        self.findings.append(f"{self.filename}:{line} {function}: rule {rule}: {construct}")

    def reach(self, name: str) -> None:
        if name not in self.checked and name not in self.queue:
            self.queue.append(name)


class _FunctionCheck:
    """Rules 1, 2, 4 and 5 on one top-level function."""

    def __init__(self, ctx: _Context, fdef: ast.FunctionDef) -> None:
        self.ctx = ctx
        self.fdef = fdef
        self.name = fdef.name
        self.params = set(_parameters(fdef))
        self.locals = {n.id for n in ast.walk(fdef) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}

    # -- helpers --------------------------------------------------------------

    def report(self, node: ast.AST, rule: int, construct: str) -> None:
        self.ctx.report(getattr(node, "lineno", self.fdef.lineno), self.name, rule, construct)

    def _local(self, name: str) -> bool:
        return name in self.params or name in self.locals

    def _is_helper(self, name: str) -> bool:
        return not self._local(name) and name in self.ctx.functions

    def _is_ops(self, node: ast.expr) -> bool:
        return isinstance(node, ast.Name) and node.id == "ops" and not self._local("ops")

    def _is_seawater(self, node: ast.expr) -> bool:
        return (isinstance(node, ast.Name) and node.id == "seawater"
                and not self._local("seawater"))

    def _range_bound(self, node: ast.expr) -> bool:
        if isinstance(node, ast.Constant):
            return type(node.value) is int
        if isinstance(node, ast.Name) and not self._local(node.id):
            return type(self.ctx.constants.get(node.id)) is int
        return False

    # -- the function ---------------------------------------------------------

    def run(self) -> None:
        fdef = self.fdef
        if isinstance(fdef, ast.AsyncFunctionDef):
            self.report(fdef, 5, "async def")
        if fdef.decorator_list:
            self.report(fdef, 5, "decorator")
        a = fdef.args
        if a.defaults or any(d is not None for d in a.kw_defaults):
            self.report(fdef, 5, "default argument")
        if a.vararg is not None:
            self.report(fdef, 5, "*args")
        if a.kwarg is not None:
            self.report(fdef, 5, "**kwargs")
        if a.kwonlyargs:
            self.report(fdef, 5, "keyword-only parameter")
        body = list(fdef.body)
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                and isinstance(body[0].value.value, str):
            body = body[1:]  # the docstring
        for node in _own_nodes(fdef):
            if isinstance(node, ast.Return) and node is not fdef.body[-1]:
                self.report(node, 2, "return before the end of the function")
        self.statements(body)

    # -- statements -----------------------------------------------------------

    def statements(self, body: Sequence[ast.stmt]) -> None:
        for stmt in body:
            self.statement(stmt)

    def statement(self, stmt: ast.stmt) -> None:
        kind = type(stmt)
        if kind in _REFUSED_STATEMENTS:
            rule, construct = _REFUSED_STATEMENTS[kind]
            self.report(stmt, rule, construct)
            if isinstance(stmt, (ast.If, ast.While)):
                self.expression(stmt.test)
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Match)):
                return
            for field in ("body", "orelse", "finalbody"):
                self.statements(getattr(stmt, field, ()))
            for handler in getattr(stmt, "handlers", ()):
                self.statements(handler.body)
            return
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                self.target(target)
            self.expression(stmt.value)
        elif isinstance(stmt, ast.AnnAssign):
            self.target(stmt.target)
            if stmt.value is not None:
                self.expression(stmt.value)
        elif isinstance(stmt, ast.AugAssign):
            self.target(stmt.target)
            self.operator(stmt, stmt.op)
            self.expression(stmt.value)
        elif isinstance(stmt, ast.Expr):
            self.expression(stmt.value)
        elif isinstance(stmt, ast.Return):
            if stmt.value is not None:
                self.expression(stmt.value)
        elif isinstance(stmt, ast.For):
            self.for_loop(stmt)
        elif isinstance(stmt, ast.Pass):
            pass
        else:
            self.report(stmt, 5, f"unsupported statement {kind.__name__}")

    def target(self, node: ast.expr) -> None:
        if isinstance(node, ast.Name):
            return
        if isinstance(node, ast.Tuple):
            for elt in node.elts:
                self.target(elt)
        elif isinstance(node, ast.Subscript):
            self.report(node, 5, "store into a subscript")
        elif isinstance(node, ast.Attribute):
            self.report(node, 5, "store into an attribute")
        elif isinstance(node, ast.Starred):
            self.report(node, 5, "* unpacking")
        elif isinstance(node, ast.List):
            self.report(node, 5, "list display")
        else:
            self.report(node, 5, f"unsupported target {type(node).__name__}")

    def for_loop(self, stmt: ast.For) -> None:
        if not isinstance(stmt.target, ast.Name):
            self.report(stmt, 4, f"for target {ast.unparse(stmt.target)} is not a name")
        it = stmt.iter
        ok = (isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range"
              and not self._local("range") and not self.ctx.range_shadowed
              and 1 <= len(it.args) <= 2 and not it.keywords
              and all(self._range_bound(arg) for arg in it.args))
        if not ok:
            self.report(stmt, 4, f"for over {ast.unparse(it)}; valid: range(c) or range(c1, c2) with int "
                                 "literals or module int constants (ops.fori_loop for value bounds)")
        if stmt.orelse:
            self.report(stmt, 4, "for ... else")
        self.statements(stmt.body)
        self.statements(stmt.orelse)

    # -- expressions ----------------------------------------------------------

    def operator(self, node: ast.AST, op: ast.operator) -> None:
        kind = type(op)
        if kind in _ALLOWED_BINOPS:
            return
        if kind in _REFUSED_BINOPS:
            self.report(node, 1, f"operator {_REFUSED_BINOPS[kind]}")
        else:
            self.report(node, 1, f"unsupported operator {kind.__name__}")

    def expression(self, node: ast.expr) -> None:
        kind = type(node)
        if kind in _REFUSED_EXPRESSIONS:
            rule, construct = _REFUSED_EXPRESSIONS[kind]
            self.report(node, rule, construct)
            if isinstance(node, ast.IfExp):
                for part in (node.test, node.body, node.orelse):
                    self.expression(part)
            return
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (str, bytes)):
                self.report(node, 5, "string or bytes constant")
        elif isinstance(node, ast.Name):
            self.name_load(node)
        elif isinstance(node, ast.Attribute):
            self.attribute(node)
        elif isinstance(node, ast.Call):
            self.call(node)
        elif isinstance(node, ast.BinOp):
            self.operator(node, node.op)
            self.expression(node.left)
            self.expression(node.right)
        elif isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                self.report(node, 2, "not")
            elif isinstance(node.op, ast.Invert):
                self.report(node, 1, "operator ~")
            self.expression(node.operand)
        elif isinstance(node, ast.BoolOp):
            self.report(node, 2, "and" if isinstance(node.op, ast.And) else "or")
            for value in node.values:
                self.expression(value)
        elif isinstance(node, ast.Compare):
            if len(node.ops) > 1:
                self.report(node, 2, "chained comparison")
            for op in node.ops:
                if type(op) in _REFUSED_COMPARE:
                    self.report(node, 1, f"operator {_REFUSED_COMPARE[type(op)]}")
            self.expression(node.left)
            for comparator in node.comparators:
                self.expression(comparator)
        elif isinstance(node, ast.Tuple):
            for elt in node.elts:
                self.expression(elt)
        elif isinstance(node, ast.Subscript):
            index = node.slice
            if not (isinstance(index, ast.Constant) and type(index.value) is int and index.value >= 0):
                self.report(node, 5, f"subscript [{ast.unparse(index)}]; valid: an int literal index")
            self.expression(node.value)
        else:
            self.report(node, 5, f"unsupported expression {kind.__name__}")

    def name_load(self, node: ast.Name) -> None:
        name = node.id
        if self._local(name):
            return
        if name == "ops":
            self.ctx.ops_used = True
        elif name == "seawater":
            self.ctx.seawater_used = True
        elif name in self.ctx.functions:
            self.ctx.reach(name)
        elif name not in self.ctx.constants:
            self.report(node, 5, f"load of {name}; valid: a parameter, a local, ops, a helper of the module "
                                 "or a module int/float/bool constant built from literals")

    def attribute(self, node: ast.Attribute) -> None:
        if self._is_ops(node.value):
            self.ctx.ops_used = True
            if node.attr not in kelp_ops.KERNEL_NAMES:
                self.report(node, 1, f"ops.{node.attr} is not in ops.KERNEL_NAMES")
        elif self._is_seawater(node.value):
            self.ctx.seawater_used = True
            if node.attr not in kelp_seawater.KERNEL_CONSTANTS:
                self.report(node, 1, f"seawater.{node.attr} is not in seawater.KERNEL_CONSTANTS")
        else:
            self.report(node, 1, f"attribute {ast.unparse(node)}; valid: ops.<name>")

    def call(self, node: ast.Call) -> None:
        func = node.func
        fori = False
        if isinstance(func, ast.Attribute) and self._is_ops(func.value):
            self.attribute(func)
            fori = func.attr == "fori_loop"
        elif isinstance(func, ast.Attribute) and self._is_seawater(func.value):
            self.ctx.seawater_used = True
            if func.attr not in kelp_seawater.KERNEL_NAMES:
                self.report(func, 1, f"seawater.{func.attr} is not in seawater.KERNEL_NAMES")
        elif isinstance(func, ast.Name) and self._is_helper(func.id):
            self.ctx.reach(func.id)
        elif isinstance(func, ast.Name) and func.id == "range" and not self._local("range"):
            self.report(node, 1, "range outside a for header")
        else:
            self.report(node, 1, f"call of {ast.unparse(func)}; valid: ops.<name>, a helper of the module")
        if node.keywords:
            self.report(node, 5, "keyword argument in a call")
        args = list(node.args)
        if fori:
            if len(args) != 4:
                self.report(node, 4, "ops.fori_loop takes (lower, upper, body, init)")
            else:
                self.fori_body(node, args.pop(2))
        for arg in args:
            self.expression(arg)

    def fori_body(self, call: ast.Call, body: ast.expr) -> None:
        if isinstance(body, ast.Name) and self._is_helper(body.id):
            fdef = self.ctx.functions[body.id]
            a = fdef.args
            if (len(a.posonlyargs) + len(a.args) == 2 and a.vararg is None and a.kwarg is None
                    and not a.kwonlyargs):
                self.ctx.reach(body.id)
                return
        self.report(call, 4, f"ops.fori_loop body {ast.unparse(body)}; valid: the name of a top-level "
                             "function of the module with two positional parameters")


def _check(source: str, namespace: Mapping[str, Any], kernels: Sequence[str],
           filename: str) -> Tuple[List[str], List[str]]:
    tree = ast.parse(source, filename=filename)
    ctx = _Context(filename, tree, namespace)
    for name in kernels:
        if name not in ctx.functions:
            ctx.report(1, name, 1, f"kernel {name} is not a top-level function of the module")
        else:
            ctx.reach(name)
    while ctx.queue:
        name = ctx.queue.pop(0)
        ctx.checked.append(name)
        _FunctionCheck(ctx, ctx.functions[name]).run()
    if ctx.ops_used and namespace.get("ops") is not kelp_ops:
        bound = namespace.get("ops", None)
        ctx.report(_binding_line(tree, "ops"), "<module>", 1,
                   f"ops is {type(bound).__name__}, not kelp.api.ops "
                   "(from kelp.api import ops, or import kelp.api.ops as ops)")
    if ctx.seawater_used and namespace.get("seawater") is not kelp_seawater:
        bound = namespace.get("seawater", None)
        ctx.report(_binding_line(tree, "seawater"), "<module>", 1,
                   f"seawater is {type(bound).__name__}, not kelp.api.seawater "
                   "(from kelp.api import seawater, or import kelp.api.seawater as seawater)")
    return ctx.findings, ctx.checked


def check_source(source: str, namespace: Mapping[str, Any], kernels: Sequence[str], *,
                 filename: str = "<source>") -> List[str]:
    """The findings of rules 1, 2, 4 and 5 for ``kernels`` of ``source`` (and the helpers they reach).

    ``namespace`` is the module's namespace after its import: it decides what
    ``ops`` is and the values of the module constants."""
    return _check(source, namespace, kernels, filename)[0]


def _module_kernels(module: types.ModuleType) -> Tuple[List[str], List[str]]:
    """The names of the module's ``KERNEL_FUNCTIONS`` and the findings about the tuple itself."""
    findings: List[str] = []
    where = _display_path(module.__file__)
    functions = getattr(module, "KERNEL_FUNCTIONS", None)
    if not isinstance(functions, tuple):
        return [], [f"{where}:1 <module>: rule 1: KERNEL_FUNCTIONS is not a tuple of the module's kernels"]
    names = []
    for fn in functions:
        name = getattr(fn, "__name__", repr(fn))
        if not (isinstance(fn, types.FunctionType) and fn.__module__ == module.__name__
                and getattr(module, name, None) is fn):
            findings.append(f"{where}:1 <module>: rule 1: KERNEL_FUNCTIONS entry {name!r} is not a "
                            "top-level function of the module")
            continue
        names.append(name)
    return names, findings


def check_module(module: types.ModuleType) -> List[str]:
    """The findings of rules 1, 2, 4 and 5 for the ``KERNEL_FUNCTIONS`` of an imported module."""
    names, findings = _module_kernels(module)
    source = Path(module.__file__).read_text(encoding="utf-8")
    return findings + check_source(source, vars(module), names, filename=_display_path(module.__file__))


def checked_functions(module: types.ModuleType) -> FrozenSet[str]:
    """The functions ``check_module`` checks: the kernels and every helper they reach."""
    names, _ = _module_kernels(module)
    source = Path(module.__file__).read_text(encoding="utf-8")
    return frozenset(_check(source, vars(module), names, _display_path(module.__file__))[1])


# ---------------------------------------------------------------------------
# Rule 3: finite select branches, on the Python reference
# ---------------------------------------------------------------------------


def _finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite_select(cond, a, b):
    if not (_finite(a) and _finite(b)):
        raise AssertionError(f"rule 3: a branch of ops.select is not finite: select({cond!r}, {a!r}, {b!r})")
    return a if cond else b


def check_select_branches(function, rows: Sequence[Tuple[Any, ...]], monkeypatch) -> None:
    """Call ``function`` on every row with ``ops.select`` asserting finite branches.

    A domain error of the Python reference (an unguarded branch evaluated on a
    value where the formula is not defined) and a non-finite result fail as well."""
    label = f"{function.__module__}.{function.__name__}"
    with monkeypatch.context() as m:
        m.setattr(kelp_ops, "select", _finite_select)
        for row in rows:
            try:
                result = function(*row)
            except (ArithmeticError, ValueError) as exc:
                raise AssertionError(f"rule 3: {label}{row} raised {type(exc).__name__}: {exc}") from exc
            values = result if isinstance(result, tuple) else (result,)
            for value in values:
                if not _finite(value):
                    raise AssertionError(f"rule 3: {label}{row} returned a value that is not finite: {result!r}")


#: the integer dtypes a kernel may write
_INTEGER_WRITE_DTYPES = ("int32", "int8", "uint8", "int64")
#: the hooks whose kernels write properties
_PROPERTY_HOOKS = ("init_particles", "post_step", "update_state", "post_resolve")


def integer_output_positions(spec, properties) -> Dict[int, str]:
    """``{index in the returned tuple: dtype}`` of each output of the kernel ``spec``
    (of a hook of ``_PROPERTY_HOOKS``) that is an integer property of ``properties`` (the module's
    ``PropertySpec``s)."""
    if spec.hook not in _PROPERTY_HOOKS:
        return {}
    dtypes = {p.name: p.dtype for p in properties}
    return {i: dtypes[o] for i, o in enumerate(spec.outputs)
            if dtypes.get(o) in _INTEGER_WRITE_DTYPES}


def check_integer_outputs(function, rows: Sequence[Tuple[Any, ...]],
                          positions: Mapping[int, str]) -> None:
    """Call ``function`` on every row; each output at a position of ``positions`` is an integral
    value inside the range of its dtype, for ``int64`` within ``2**53`` (the driver casts it to
    that dtype).  An integer a kernel returns is compared as an integer (``float`` would round
    ``2**53 + 1`` to ``2**53``)."""
    label = f"{function.__module__}.{function.__name__}"
    for row in rows:
        result = function(*row)
        values = result if isinstance(result, tuple) else (result,)
        for i, dtype in positions.items():
            raw = values[i]
            value = int(raw) if isinstance(raw, (int, np.integer)) else float(raw)
            info = np.iinfo(dtype)
            low, high = ((-2 ** 53, 2 ** 53) if dtype == "int64"
                         else (int(info.min), int(info.max)))
            if not (math.isfinite(value) and value == math.floor(value)):
                raise AssertionError(f"rule 3: {label}{row} returned {values[i]!r} for the {dtype} "
                                     f"output {i}, which is not integral")
            if not low <= value <= high:
                raise AssertionError(f"rule 3: {label}{row} returned {values[i]!r} for the {dtype} "
                                     f"output {i}, outside [{low}, {high}]")


def _sediment_rows() -> List[Tuple[float, float, float, float]]:
    """(d, rho_p, rho_w, nu_w): sizes from 0 to 1 cm, densities on both sides of the water's and equal to it."""
    rows = []
    for d in (0.0, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2):
        for ratio in (0.5, 0.9, 0.999, 1.0, 1.001, 1.1, 2.5):
            for rho_w in (1000.0, 1027.5):
                for nu_w in (1.0e-6, 1.8e-6):
                    rows.append((d, ratio * rho_w, rho_w, nu_w))
    return rows


def _drag_rows() -> List[Tuple[Any, ...]]:
    """The sediment rows with a noise amplitude and fixed draw keys (seed, real_id, pid, g, module_id)."""
    rows = []
    for pid, (d, rho_p, rho_w, nu_w) in enumerate(_sediment_rows()):
        sigma_w = (0.0, 1e-3)[pid % 2]
        rows.append((d, rho_p, rho_w, nu_w, sigma_w, 12345, 0, pid, 7, 34))
    return rows


def _speed_rows() -> List[Tuple[float]]:
    """A speed in m/s: zero of both signs, sinking and rising, small and large."""
    return [(w,) for w in (0.0, -0.0, 1e-6, -1e-6, 1e-3, -1e-3, 0.5, -0.5, 10.0)]


def _draw_rows() -> List[Tuple[Any, ...]]:
    """(w, seed, real_id, pid, release_g, module_id): seeds and keys at both ends of 64 bits."""
    rows = []
    for w in (0.0, 1e-3, -2e-2):
        for seed in (0, 12345, 2**64 - 1):
            for pid, release_g in ((0, 0), (7, 3), (2**40, 2**31)):
                rows.append((w, seed, 3, pid, release_g, 45))
    return rows


def _echo_term_rows() -> List[Tuple[float, ...]]:
    """The eleven inputs of the vertical velocity hook, then their eleven coefficients."""
    rows = []
    for t, time_dir, sub_step in ((0.0, 1.0, 0), (3.1536e9, -1.0, 7), (-86400.0, 1.0, 2**32)):
        inputs = (t, abs(t) + 600.0, 600.0, time_dir, -179.5, 89.9, 12.5, 150.0, sub_step, 0.0, 4000.0)
        coefficients = tuple((j + 1) * 1e-9 for j in range(11))
        rows.append(inputs + coefficients)
    return rows


def _post_code_rows() -> List[Tuple[Any, ...]]:
    """(code, x): every status and reason code at the edges, with a depth on both sides of zero,
    a column with ``z_top == z_bot``, a zero step and the unsigned maxima."""
    xs = (0.0, -0.0, 2.5, 4000.0, 0, 2**64 - 1)
    return [(code, x) for code in (0, 1, 3, 6, 8, -128, 127) for x in xs]


def _post_draw_rows() -> List[Tuple[Any, ...]]:
    """(seed, real_id, pid, g, module_id): keys at both ends of 64 bits."""
    rows = []
    for seed in (0, 12345, 2**64 - 1):
        for pid, g in ((0, 0), (7, 3), (2**64 - 1, 2**64 - 1)):
            rows.append((seed, 3, pid, g, 60))
    return rows


def _post_reenter_rows() -> List[Tuple[Any, ...]]:
    """(status0, reason0, z_top, z_bot, depth, owner_reason): the step-start codes at the edges,
    a column with ``z_top == z_bot`` (0 and 2.0 m), a depth above, inside and below the column."""
    rows = []
    for status0, reason0 in ((6, 3), (6, 0), (1, 3), (0, 0), (-128, 127)):
        for z_top, z_bot in ((0.0, 0.0), (0.0, 2.0), (0.0, 4000.0), (2.0, 2.0)):
            for depth in (0.0, 2.5, 5000.0):
                rows.append((status0, reason0, z_top, z_bot, depth, 3.0))
    return rows


def _dvm_column_rows() -> List[Tuple[Any, ...]]:
    """(z_refl, dt_sub, z_top, z_bot, lon_geo, lat_geo, n_j2000): depths at the surface, inside
    and at the bed of a 300 m column and of a column of zero height; one second and 600 s; the
    poles, the date line and the equator; 1958, 2000-01-01 12:00 and 2009 (half a day)."""
    return [(z, dt, 0.0, bot, lon, lat, n) for z in (0.0, 25.0, 300.0) for dt in (1.0, 600.0)
            for bot in (0.0, 300.0) for lon, lat in ((5.0, 60.0), (-180.0, -90.0), (180.0, 90.0),
                                                     (0.0, 0.0))
            for n in (-15340.25, 0.0, 3407.5)]


def _dvm_solar_switch_rows() -> List[Tuple[Any, ...]]:
    """The column rows with classical bands at 0.01/0.005 m/s and ``h_c = 0``, and with bands of
    zero width at the extreme speeds and ``h_c = -18`` degrees."""
    bands = ((0.01, 0.005, 100.0, 150.0, 0.0, 30.0, 0.0),
             (1e-5, 0.3, 0.0, 0.0, 400.0, 400.0, math.sin(-18.0 * math.pi / 180.0)))
    return [row + b for row in _dvm_column_rows() for b in bands]


def _dvm_isolume_rows() -> List[Tuple[Any, ...]]:
    """The column rows with both forms of the twilight (``eps`` 0 the default one), the default
    attenuation and limits, and with no night light
    (``i_s = 0``), the largest attenuation, a deadband and limits below the column."""
    light = ((0.01, 0.01, 5e-3, 1.0, 1e-6, 1e-3, 0.04, 0.0, 0.0, 1.7976931348623157e308),
             (0.01, 0.01, 5e-3, 1.0, 1e-6, 0.0, 0.04, 0.0, 0.0, 1.7976931348623157e308),
             (0.3, 1e-5, 1e-3, 1500.0, 0.0, 0.0, 2.0, 5.0, 350.0, 400.0),
             (0.3, 1e-5, 1e-3, 1500.0, 0.0, 1e-9, 2.0, 5.0, 350.0, 400.0))
    return [row + b for row in _dvm_column_rows() for b in light]


def _chl_rows() -> List[Tuple[float, float]]:
    """(chl, chl_ok): a valid Chl of 2, 0, -1 (negative) and 1e4 mg m-3, and the value the
    driver passes for a missing sample (0 with ``chl_ok`` 0)."""
    return [(2.0, 1.0), (0.0, 1.0), (-1.0, 1.0), (1.0e4, 1.0), (0.0, 0.0)]


def _light_rows() -> List[Tuple[float, float]]:
    """(light, light_ok): no light (``I0`` below the floor), negative, ordinary and very large
    light, and the value the driver passes for a missing sample (0 with ``light_ok`` 0)."""
    return [(0.0, 1.0), (-5.0, 1.0), (100.0, 1.0), (1.0e6, 1.0), (0.0, 0.0)]


def _dvm_head_rows() -> List[Tuple[Any, ...]]:
    """(z_refl, dt_sub, z_top, z_bot): the depths, sub-steps and columns of the column rows."""
    return sorted({row[:4] for row in _dvm_column_rows()})


def _dvm_field_rows(chl: bool) -> List[Tuple[Any, ...]]:
    """The column head rows with every light row (and with ``chl`` every Chl row) at the
    default constants (f_par 0.43) and at extreme ones (par0, the largest attenuation, a
    deadband, limits below the column)."""
    rows = []
    for head in _dvm_head_rows():
        for light in _light_rows():
            for c in (_chl_rows() if chl else [()]):
                if chl:
                    consts = ((0.01, 0.01, 1e-3, 0.43, 0.04, 0.03, 0.0, 0.0,
                               1.7976931348623157e308),
                              (0.3, 1e-5, 5.0, 1.0, 2.0, 0.0, 5.0, 350.0, 400.0))
                else:
                    consts = ((0.01, 0.01, 1e-3, 0.43, 0.04, 0.0, 0.0, 1.7976931348623157e308),
                              (0.3, 1e-5, 5.0, 1.0, 2.0, 5.0, 350.0, 400.0))
                for k in consts:
                    rows.append(head + light + tuple(c) + k)
    return rows


def _dvm_solar_chl_rows() -> List[Tuple[Any, ...]]:
    """The column rows with every Chl row, the default light and the extreme one."""
    light = ((0.01, 0.01, 5e-3, 1.0, 1e-6, 1e-3, 0.04, 0.03, 0.0, 0.0, 1.7976931348623157e308),
             (0.01, 0.01, 5e-3, 1.0, 1e-6, 0.0, 0.04, 0.03, 0.0, 0.0, 1.7976931348623157e308),
             (0.3, 1e-5, 1e-3, 1500.0, 0.0, 1e-9, 2.0, 0.0, 5.0, 350.0, 400.0))
    return [row + c + b for row in _dvm_column_rows() for c in _chl_rows() for b in light]


def _under_ice(rows, at: int) -> List[Tuple[Any, ...]]:
    """``rows`` with ``under_ice`` 0 and 1 put in after the solar time."""
    return [row[:at] + (ice,) + row[at:] for row in rows for ice in (0.0, 1.0)]


def _dvm_phase_rows() -> List[Tuple[Any, ...]]:
    """(lon_geo, lat_geo, n_j2000, sin_h_c): the positions and times of the column rows with
    ``h_c`` at -18, 0 and 10 degrees (the ends of its range) and, per position and time,
    ``sin h_c`` exactly the sun's ``sin h`` (the boundary: night)."""
    from kelp.modules.dvm import sin_solar_elevation
    rows = []
    for lon, lat, n in sorted({row[4:] for row in _dvm_column_rows()}):
        for h_c in (-18.0, 0.0, 10.0):
            rows.append((lon, lat, n, math.sin(h_c * math.pi / 180.0)))
        rows.append((lon, lat, n, sin_solar_elevation(n, lon, lat)))
    return rows


def _reentrain_rows() -> List[Tuple[Any, ...]]:
    """(status0, reason0, z_top, z_bot, dt, tau, d1, d2, seed, real_id, pid, g, module_id): the
    step-start codes at the edges; a column with ``z_top == z_bot`` (0 and 2 m), shallower than
    ``d1``, between ``d1`` and ``d2`` and deeper; ``p = 1``, ``tau`` 1e-300 and 1e300; ``d1 = 0``;
    the keys at both ends of 64 bits."""
    rows = []
    keys = ((12345, 3, 1007, 40), (0, 0, 0, 0), (2**64 - 1, 2**64 - 1, 2**64 - 1, 2**64 - 1))
    for status0, reason0 in ((6, 3), (6, 0), (1, 3), (7, 4), (0, 0), (-128, 127)):
        for z_top, z_bot in ((0.0, 0.0), (0.0, 1.0), (0.0, 2.5), (0.0, 4000.0), (1.0, 50.0),
                             (2.0, 2.0)):
            for dt, tau in ((600.0, 12.0), (600.0, 3600.0), (600.0, 1e-300), (600.0, 1e300),
                            (1e-3, 1e300)):
                for d1, d2 in ((2.0, 3.2), (0.0, 3.2)):
                    for seed, real_id, pid, g in keys:
                        rows.append((status0, reason0, z_top, z_bot, dt, tau, d1, d2, seed,
                                     real_id, pid, g, 32))
    return rows


def _resuspend_rows() -> List[Tuple[Any, ...]]:
    """(status0, reason0, z_top, z_bot, dt, u_bed, v_bed, u_bed_ok, v_bed_ok, tau_c, lift_rate,
    lift_height, cd_rho, w_sink, n_lifts, seed, real_id, pid, g, module_id): the step-start codes at
    the edges; a column with ``z_top == z_bot``, one shallower than the height and deeper ones; no
    current, a stress equal to the critical one, just above it and far above; each component
    without a value; ``P = 1`` and a rate of 1e-300; the keys at both ends of 64 bits."""
    rows = []
    keys = ((12345, 3, 1007, 40), (0, 0, 0, 0), (2**64 - 1, 2**64 - 1, 2**64 - 1, 2**64 - 1))
    speeds = ((0.0, 0.0, 1.0, 1.0), (0.3, -0.4, 1.0, 1.0), (2.0, 0.0, 1.0, 1.0),
              (0.3, 0.4, 0.0, 1.0), (0.3, 0.4, 1.0, 0.0))
    even = 2.5625 * (0.3 * 0.3 + 0.4 * 0.4)
    for status0, reason0 in ((7, 4), (7, 10), (6, 3), (1, 0), (0, 0), (-128, 127)):
        for z_top, z_bot in ((0.0, 0.0), (0.0, 0.5), (0.0, 4000.0), (2.0, 50.0)):
            for speed in speeds:
                for tau_c in (0.12, even):
                    for rate in (1.0e-3, 1.0e3, 1e-300):
                        for seed, real_id, pid, g in keys:
                            rows += [(status0, reason0, z_top, z_bot, 600.0) + speed
                                     + (tau_c, rate, 1.0, 2.5625, w, 3, seed, real_id, pid, g, 32)
                                     for w in (0.0, 1.0e-3, -1.0e-3)]
    return rows


def _resuspend_waves_rows() -> List[Tuple[Any, ...]]:
    """The inputs of ``resuspend_waves``: those of :func:`_resuspend_rows` that differ in the status
    and the current, in water as deep as the last number of ``waves`` (``z_bot``), with (hs, hs_ok,
    period, period_ok, period_ratio, grain, n_no_waves) before the keys: a calm sea, each value missing, a period of 0, no depth, breaking waves,
    water so deep that the speed at the bed underflows, silt and gravel."""
    waves = ((1.0, 1.0, 4.0, 1.0, 1.0, 10.0), (0.0, 1.0, 4.0, 1.0, 1.0, 10.0),
             (0.0, 0.0, 4.0, 1.0, 1.0, 10.0), (1.0, 1.0, 0.0, 0.0, 1.28, 10.0),
             (1.0, 1.0, 0.0, 1.0, 1.28, 10.0), (1.0, 1.0, 4.0, 1.0, 1.0, 0.0),
             (12.0, 1.0, 15.0, 1.0, 1.28, 0.05), (12.0, 1.0, 2.0, 1.0, 1.0, 6000.0))
    rows = {row[:2] + (0.0, depth) + row[4:15] + wave + (grain, 3) + row[15:] for row in _resuspend_rows()
            if row[10] == 1.0e-3 and row[18] == 40
            for *wave, depth in waves for wave in (tuple(wave),) for grain in (1.0e-6, 2.0e-4, 0.1)}
    return sorted(rows)


def _on_sigma(rows) -> List[Tuple[Any, ...]]:
    """Rows of a lift-off kernel with (roughness, bed_share, z0b_min, z_dry) after ``cd_rho``, as
    its twin for sigma meshes takes them: a drag coefficient, silt and ripples, a thin and a thick
    lowest layer; a bed above, at and below that of a dry column; no water at all."""
    columns = ((0.0, 0.05, 0.1, 0.4), (2.0e-4, 0.05, 0.1, 0.4), (6.0e-3, 0.5, 0.1, 0.4),
               (4.0e-4, 0.001, 0.0, 0.0), (4.0e-4, 0.05, 0.1, 0.5))
    return [row[:13] + column + row[13:] for row in rows for column in columns]


def _on_terrain(rows) -> List[Tuple[Any, ...]]:
    """Rows of a lift-off kernel with (bed_layer_dz, roughness) in place of ``cd_rho``, as its twin
    for layers that follow the bottom takes them: no cell, a layer of 1 mm, a thin and a thick one."""
    layers = ((0.0, 4.0e-4), (1.0e-3, 6.0e-3), (0.2, 2.0e-4), (400.0, 4.0e-4))
    return [row[:12] + layer + row[13:] for row in rows for layer in layers]


def _sea_ice_rows() -> List[Tuple[Any, ...]]:
    """The 29 inputs of ``sea_ice_post``: every (step-start, post-hook status, reason) pair the
    kernel meets (ALIVE, stranded in the step, LANDFAST, a remapped exit, SURFACED, the int8
    edges); ice, ``conc_min`` itself, ice-free and not valid (0, as the evaluation gives it);
    clean, all-masked, exit and both steps; the five constant sets (no LANDFAST, each gate, longer
    streak limits, no year class); and cycled through them: the ice speed, the coastal flag and
    the nearest-node depth, both hemispheres and the equator, the year-class calendar rows with
    ``cal_dyear`` 0, 1 and 2, both time directions, and the counters at the edges their integer
    outputs can reach (``y + 1`` at the int8 top)."""
    import itertools
    codes = ((1, 1, 0), (1, 2, 0), (1, 2, 9), (2, 2, 9), (2, 2, 0), (1, 3, 2), (6, 6, 3),
             (-128, 127, 127))
    concs = ((0.9, 1.0), (0.15, 1.0), (0.10, 1.0), (0.0, 0.0), (0.95, 1.0))
    flags = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    consts = ((0.15, 1.0, 1.0, 0.01, 0.85, 7.0, 1.0, 1.0, 25.0, 1.0),
              (0.15, 1.0, 0.0, 0.01, 0.85, 7.0, 1.0, 1.0, 25.0, 0.0),
              (0.4, 3.0, 1.0, 0.02, 0.9, 1.0, 2.0, 0.0, 25.0, 1.0),
              (0.15, 1.0, 1.0, 0.01, 0.85, 1008.0, 1.0, 2.0, 10.0, 1.0),
              (0.01, 2.0, 1.0, 1e-9, 0.99, 1.0, 1.0, 1.0, 1e-3, 1.0))
    places = ((0.0, 1000.0, 75.0), (1.0, 10.0, 0.0), (1.0, 0.0, -1e-9), (0.0, -5.0, -70.0),
              (1.0, 25.0, 89.9))
    speeds = (0.0, 0.004, 0.0275, 1e-12)
    dates = ((601.0, 602.0, 0.0), (914.5, 915.0, 0.0), (915.0, 916.0, 0.0), (314.5, 315.0, 0.0),
             (1231.5, 101.5, 1.0), (800.0, 101.0, 1.0), (1231.0, 401.0, 1.0),
             (1231.0, 101.0, 2.0))
    counters = ((0.0, 0.0, 0.0, 0.0), (2.0, 6.0, 0.0, 5.0), (0.0, 0.0, 1.0, 0.0),
                (4.0, 1007.0, 3.0, 126.0), (1.0, 0.0, 0.0, -128.0))
    rows = []
    for n, (code, conc, flag, const) in enumerate(itertools.product(codes, concs, flags, consts)):
        coastal, depth, lat = places[n % len(places)]
        md0, md, dyear = dates[n % len(dates)]
        rows.append(((1.0, -1.0)[n % 2],) + code + conc
                    + (speeds[n % len(speeds)],) + flag + (coastal, depth, lat, md0, md, dyear)
                    + counters[n % len(counters)] + const)
    return rows


#: the last double below x (one ulp)
def _below(x: float) -> float:
    return math.nextafter(x, -math.inf)


#: the last count an int32 property takes one more step from
_COUNT_TOP = 2.0 ** 31 - 2.0


def _two_state_post_rows(two_d: bool) -> List[Tuple[Any, ...]]:
    """The inputs of a two-state ``post_step`` kernel: every step-start and post-hook pair (water,
    a slick, frozen in, LANDFAST, stranded, stranded in the step, the int8 edges); the concentration
    at ``A_in``, ``A_out``, ``conc_floor``, ``A_fast`` and one ulp below each, and not valid (0);
    the all-masked flags of the step and of its end; the residence, streak and gate constants of
    six runs; and cycled through them: the ice speed at ``u_fast`` and one ulp below, the coastal
    flag, the bed depth at ``H_entrain`` and ``depth_max`` and beside them, the counters at 0,
    inside and at the int32 top, and in 3-D the depth at ``z_entrain`` and beside it over beds
    above and below ``z_release``."""
    import itertools
    codes = ((1, 0, 1, 0), (6, 3, 6, 3), (6, 11, 6, 11), (2, 9, 2, 9), (2, 0, 2, 0),
             (6, 11, 2, 0), (1, 0, 2, 0), (7, 4, 7, 4), (-128, 127, 127, -128))
    concs = [(x, 1.0) for a in (0.40, 0.15, 0.01, 0.85) for x in (a, _below(a))] + [(0.0, 0.0),
                                                                                    (0.95, 1.0)]
    masked = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    # a_in a_out n_in n_out n_res_water n_res_ice h_gate h_entrain landfast u_fast a_fast n_fast
    # n_release gate depth_max
    consts = ((0.40, 0.15, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.01, 0.85, 7.0, 1.0, 1.0, 25.0),
              (0.40, 0.15, 3.0, 4.0, 8.0, 8.0, 1.0, 30.0, 1.0, 0.01, 0.85, 3.0, 2.0, 0.0, 25.0),
              (0.40, 0.40, 1.0, 1.0, 1.0, 100.0, 1.0, 30.0, 1.0, 0.01, 0.85, 1.0, 1.0, 1.0, 25.0),
              (0.40, 0.15, 1.0, 1.0, 1.0, 100.0, 0.0, 0.0, 1.0, 0.01, 0.85, 1.0, 1.0, 2.0, 25.0),
              (0.01, 0.01, 1.0, 1.0, 1.0, 1.0, 1.0, 1e-3, 1.0, 1e-9, 0.99, 1008.0, 9.0, 2.0, 1e-3))
    speeds = (0.0, 0.01, _below(0.01), 0.3)
    places = ((0.0, 1000.0), (1.0, 30.0), (1.0, 25.0), (0.0, -5.0), (1.0, 0.0), (0.0, 30.5))
    counters = ((0.0,) * 5, (2.0, 2.0, 3.0, 2.0, 1.0), (7.0, 0.0, 0.0, 6.0, 0.0),
                (99.0, 1.0, 1.0, 0.0, 8.0), (_COUNT_TOP,) * 5)
    columns = ((0.0, 0.0, 4000.0), (10.0, 0.0, 12.0), (math.nextafter(10.0, 11.0), 0.0, 12.0),
               (0.5, 0.0, 6.0), (0.0, 0.0, 0.0))
    depths = ((10.0, 0.0), (10.0, 8.0), (0.0, 0.0))
    rows = []
    for n, (code, conc, am, const) in enumerate(itertools.product(codes, concs, masked, consts)):
        row = tuple(float(c) for c in code)
        if not two_d:
            row += columns[n % len(columns)]
        row += conc + (speeds[n % len(speeds)],) + am + places[n % len(places)]
        row += counters[(n // 3) % len(counters)]
        row += const
        if not two_d:
            row += depths[n % len(depths)]
        rows.append(row)
    return rows


def _two_state_book_rows(counts: bool, diag: bool, thick: bool) -> List[Tuple[Any, ...]]:
    """The inputs of a two-state ``post_resolve`` kernel: every pair of the previous step (not
    yet released, water, a slick, frozen in, LANDFAST, stranded) with every resolved pair
    (terminal ones too), both initial states, the forced flag and the three values of the deferred
    one; cycled: the counters at 0,
    inside and at the int32 top, valid and invalid samples with none and one before."""
    import itertools
    base = ((4, 0), (1, 0), (6, 3), (6, 11), (2, 9), (2, 0))
    after = ((1, 0), (6, 3), (6, 11), (2, 9), (2, 0), (3, 2), (5, 0), (8, 5), (7, 4))
    counters = ((0.0, 0.0), (3.0, 1.0), (_COUNT_TOP, _COUNT_TOP))
    samples = ((0.9, 1.0, 0.0, -1.0), (0.0, 0.0, 21600.0, -1.0), (0.15, 1.0, 3.0e9, 0.3),
               (0.0, 0.0, 0.0, 0.4))
    rows = []
    for n, (b, a, init_ice, forced) in enumerate(itertools.product(base, after, (0.0, 1.0),
                                                                   (0.0, 1.0))):
        res, e = counters[n % len(counters)]
        row = (float((0, 7, _COUNT_TOP)[n % 3]),) + b + a + ((10.0, 75.0), (-180.0, -90.0))[n % 2]
        row += (res, e)
        if counts:
            row += (forced, float((n // 4) % 3)) + (counters[(n // 2) % len(counters)][1],) * 9
        if diag:
            conc, ok, t_in, a_min = samples[(n // 5) % len(samples)]
            start = b if b[0] != 4 else ((6, 11) if init_ice else (1, 0))
            row += (21600.0,) + start + (float(n % 2), conc, ok, t_in, a_min)
        if thick:
            row += (1.5 * ok, ok, (-1.0, 2.0)[n % 2])
        rows.append(tuple(float(x) for x in row) + (init_ice,))
    return rows


def _pure_book_rows(diag: bool, thick: bool) -> List[Tuple[Any, ...]]:
    """The inputs of a pure-ice ``post_resolve`` kernel: the release step and a later one, the
    pairs a pure-ice step starts and ends with (an ice end, an exit, a stranding, LANDFAST, a
    mortality), the all-masked and outside flags, valid and invalid samples at both ends of the
    step, none and one LANDFAST entry before and the count at the int32 top."""
    import itertools
    pairs = ((1, 0, 1, 0), (1, 0, 8, 5), (1, 0, 3, 2), (1, 0, 2, 0), (1, 0, 2, 9), (2, 9, 2, 9),
             (2, 9, 1, 0), (2, 0, 2, 0), (2, 0, 8, 5), (1, 0, 8, 7))
    concs = ((0.9, 1.0, 0.8, 1.0), (0.0, 0.0, 0.8, 1.0), (0.1, 1.0, 0.0, 0.0),
             (0.0, 0.0, 0.0, 0.0))
    rows = []
    for n, (pair, conc, am, out, (g, rel)) in enumerate(itertools.product(
            pairs, concs, (0.0, 1.0), (0.0, 1.0), ((0.0, 0.0), (_COUNT_TOP, 5.0)))):
        row = (g,) + pair + (am,) + conc + ((10.0, 75.0), (-180.0, -90.0))[n % 2]
        row += ((0.0, 1.0, _COUNT_TOP)[n % 3],)
        if diag:
            row += (rel, 600.0) + pair[:2] + (out,) + ((0.0, -1.0), (1.0e6, 0.3))[n % 2]
        if thick:
            row += (2.0 * conc[1], conc[1], 1.2 * conc[3], conc[3], (-1.0, 1.7)[n % 2])
        rows.append(tuple(float(x) for x in row))
    return rows


def _windage_rows(form: str, relative: bool) -> List[Tuple[Any, ...]]:
    """The inputs of a windage ``velocity_add`` kernel (``form``: ``surface`` (2-D), ``taper`` or
    ``surface_only``): both time directions; depths at and above the surface, inside the taper,
    at its depth and below it, ALIVE and SURFACED (3-D only); the ocean at rest and moving
    (relative wind only); a valid wind, a missing one and each component missing alone; the wind
    factor 0 and 0.03; the taper depths 0.1 m and 10 m (taper only)."""
    import itertools
    depths = ((0.0, 1.0),) if form == "surface" else tuple(
        itertools.product((-0.4, 0.0, 0.05, 0.1, 0.2, 3.0), (1.0, 6.0)))
    bases = ((0.0, 0.0), (0.5, -0.3)) if relative else ((0.0, 0.0),)
    winds = ((10.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), (6.0, 0.0, 1.0, 0.0),
             (0.0, -10.0, 0.0, 1.0))
    tapers = (0.1, 10.0) if form == "taper" else (None,)
    rows = []
    for time_dir, (z, status), base, wind, alpha, depth_m in itertools.product(
            (1.0, -1.0), depths, bases, winds, (0.0, 0.03), tapers):
        row = (time_dir,)
        if form != "surface":
            row += (z, status)
        if relative:
            row += base
        row += wind + (alpha,)
        if depth_m is not None:
            row += (depth_m,)
        rows.append(row)
    return rows


def _stokes_profile_rows() -> List[Tuple[Any, ...]]:
    """``(time_dir, z, status, ust0, vst0, ust0_ok, vst0_ok, hs, hs_ok, T, T_ok, c_v)``: both
    directions; the surface, 0.1 m, the depth of ``2kd = 100`` and 1e6 m (the cap of the Phillips
    ``x``); ``ALIVE`` and ``SURFACED``; a present, a calm, a missing and a half-missing surface
    sample; a valid transport, a zero height with a valid period, a zero height and period, a
    height of 101 m, periods of 0 and 0.05 s, and each of the height and period flags 0."""
    vectors = ((0.08, 0.06, 1.0, 1.0), (0.1, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0),
               (0.0, 0.0, 0.0, 0.0), (0.08, 0.06, 1.0, 0.0), (-0.08, -0.06, 1.0, 1.0))
    waves = ((2.0, 1.0, 6.0, 1.0), (0.0, 1.0, 6.0, 1.0), (0.0, 1.0, 0.0, 1.0),
             (101.0, 1.0, 6.0, 1.0), (2.0, 1.0, 0.0, 1.0), (2.0, 1.0, 0.05, 1.0),
             (0.0, 0.0, 6.0, 1.0), (2.0, 1.0, 0.0, 0.0), (100.0, 1.0, 0.1, 1.0))
    rows = []
    for td in (1.0, -1.0):
        for z in (0.0, 0.1, 675.4424205218054, 1e6):
            for status in (1.0, 6.0):
                for vec in vectors:
                    for wave in waves:
                        rows.append((td, z, status) + vec + wave + (0.86,))
    return rows


def _stokes_surface_rows() -> List[Tuple[Any, ...]]:
    """``(time_dir, ust0, vst0, ust0_ok, vst0_ok)``: present, calm, missing and half-missing."""
    return [(td,) + vec for td in (1.0, -1.0)
            for vec in ((0.08, 0.06, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0),
                        (0.08, 0.06, 0.0, 1.0), (0.08, 0.06, 1.0, 0.0), (-3.0, 2.0, 1.0, 1.0))]


#: weights of a super-individual: 0, subnormal, 1, a million, near the top of float64
_BGC_WEIGHTS = (0.0, 5e-324, 1.0, 1e6, 1e300)


def _bgc_q10_rows() -> List[Tuple[Any, ...]]:
    """(dt, n, m0, temp, temp_ok, q10, t_ref, temp_offset, x_max, invalid): a missing temperature
    (the drivers hand over 0 with ``ok`` 0), temperatures at and around ``t_ref``, in kelvin and
    far beyond the limit of the exponent on both sides, ``q10`` above and below 1, next to 1 and
    at both ends; no rate, a common one and a huge one."""
    rows = []
    for q10 in (2.0, 0.5, 1.0 + 2.0 ** -52, 1e-300, 1e300):
        x_max = 700.0 / abs(math.log(q10))
        for temp, ok, offset in ((0.0, 0.0, 0.0), (0.0, 0.0, 273.15), (10.0, 1.0, 0.0),
                                 (-1.9, 1.0, 0.0), (293.15, 1.0, 273.15), (1e6, 1.0, 0.0),
                                 (-1e6, 1.0, 0.0), (1e300, 1.0, 0.0)):
            for m0 in (0.0, 1e-6, 1.0):
                for n, invalid in zip(_BGC_WEIGHTS, (0, 1, 240, 2 ** 31 - 2, 7)):
                    rows.append((3600.0, n, m0, temp, ok, q10, 10.0, offset, x_max, invalid))
    return rows


def _bgc_field_rows() -> List[Tuple[Any, ...]]:
    """(dt, n, rate, rate_ok, rate_factor, invalid): a missing, a negative, a zero, a common and
    a huge rate, in 1/s and 1/d."""
    return [(3600.0, n, rate, ok, factor, invalid)
            for rate, ok in ((0.0, 0.0), (-1e-9, 1.0), (-0.0, 1.0), (0.0, 1.0), (0.2, 1.0),
                             (1e300, 1.0))
            for factor in (1.0, 1.0 / 86400.0)
            for n, invalid in zip(_BGC_WEIGHTS, (0, 1, 240, 2 ** 31 - 2, 7))]


def _oil_mass_rows() -> List[Tuple[Any, ...]]:
    """``(oil_mass, q)``: whole quanta, a fraction of one, the ties 0.5, 1.5 and 2.5, the default
    quantum and its largest count, and a count just below the bound ``2**53``."""
    q = 2.0 ** -24
    return ([(m, q) for m in (1.0, 0.1, 0.5 * q, 1.5 * q, 2.5 * q, 1e-300)]
            + [(50.0, 50.0 * q), (2.0 ** 53 - 1.0, 1.0), (1.0, 0.3), (1e-307, 1e-307)])


def _oil_drag_rows() -> List[Tuple[Any, ...]]:
    """``(status, time_dir, u10, v10, u10_ok, v10_ok, alpha_w)``: every status and an unknown one,
    a wind, a calm, a missing wind (0 beside ``ok = 0``) and one missing component."""
    winds = ((8.0, -6.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0),
             (8.0, 0.0, 1.0, 0.0), (-80.0, 80.0, 1.0, 1.0))
    return [(float(status), td, *wind, factor) for status in (0, 1, 2, 3, 6, 8, 127)
            for td in (1.0, -1.0) for wind in winds for factor in (0.02, 0.1)]


def _oil_lock_rows() -> List[Tuple[Any, ...]]:
    """``(lock_conc, lock_conc_ok, lock_uv_ok)``: both ends of the ramp and values beside them, a
    missing concentration (0 beside ``ok = 0``), with and without an ice velocity."""
    return [(conc, ok, uv) for conc, ok in
            ((0.0, 0.0), (0.0, 1.0), (0.3, 1.0), (_below(0.3), 1.0), (0.55, 1.0), (0.8, 1.0),
             (_below(0.8), 1.0), (1.0, 1.0)) for uv in (0.0, 1.0)]


def _oil_stage2_rows(column: bool) -> List[Tuple[Any, ...]]:
    """The inputs of ``oil_stage2_v1_surface`` (``column``: ``oil_stage2_v1_column``): slicks and
    droplets with usable samples and each one missing (0.0 with the flag 0, as the driver writes
    it); each process switched off with the constants of the preflight, and a film of 0 m; cold
    and warm water, calm to 60 m/s, oil lighter than, equal to and heavier than the water, thin
    and stiff oil, a sheen, droplets of 0 m to 5 cm; the largest whole masses and counts."""
    import itertools
    top = 2.0 ** 31 - 2.0
    rho_w = float(seawater_reference.seawater_state(10.0, 35.0, 0.0, "eos80")[2])
    base = dict(
        dt=600.0, status=6.0, z=0.0, temp=10.0, temp_ok=1.0, salt=35.0, salt_ok=1.0, u10=9.0,
        v10=-3.0, u10_ok=1.0, v10_ok=1.0, hs=2.0, hs_ok=1.0, per=7.0, per_ok=1.0, oil_d=3e-4,
        oil_mass=1.0, oil_q0=2.0 ** 24, oil_mass_evap=0.0, oil_f_evap=0.1, n_ts=0.0, n_wind=top,
        n_light=0.0, n_pour=top, teos10=0.0, temp_offset=0.0, evap_scheme=1.0, pct_d=15.0,
        f_max=0.6, p0_bar=0.0, film_m=1.0, entrain=1.0, jonswap=0.0, fetch=170000.0,
        johansen=0.0, wind_used=1.0, q=2.0 ** -24, rho_o=880.0, mu_o=0.05, sigma_ow=0.022)
    medslik = dict(evap_scheme=2.0, pct_d=0.0, p0_bar=0.05, film_m=0.02)
    processes = (
        {}, dict(teos10=1.0, temp=283.15, temp_offset=273.15), medslik,
        dict(evap_scheme=0.0, pct_d=0.0, f_max=1.0),
        dict(jonswap=1.0, hs=0.0, per=1.0), dict(hs=0.0, per=1.0, entrain=0.0, wind_used=0.0),
        dict(johansen=1.0), {**medslik, "film_m": 0.0}, {**medslik, "film_m": 1e-9})
    samples = (
        {}, dict(temp=0.0, temp_ok=0.0), dict(salt=0.0, salt_ok=0.0), dict(salt=-1.0),
        dict(u10=0.0, v10=0.0, u10_ok=0.0, v10_ok=0.0), dict(u10=0.0, v10=0.0),
        dict(u10=60.0), dict(u10=1e-6, v10=0.0), dict(hs=0.0, hs_ok=0.0, per=0.0, per_ok=0.0),
        dict(hs=0.0), dict(hs=101.0), dict(per=0.0))
    oils = (
        dict(rho_o=rho_w), dict(rho_o=float(np.nextafter(rho_w, 0.0))), dict(rho_o=1099.9),
        dict(rho_o=600.1, sigma_ow=0.0999), dict(sigma_ow=0.0011), dict(mu_o=1e-6),
        dict(mu_o=1e4), dict(oil_d=0.0), dict(oil_d=1e-6), dict(oil_d=0.05), dict(oil_f_evap=0.0),
        dict(oil_f_evap=1.0, f_max=1.0), dict(oil_f_evap=0.6), dict(pct_d=0.0),
        dict(pct_d=100.0), dict(dt=1.0), dict(dt=86400.0), dict(fetch=1e-3), dict(fetch=1e9),
        dict(oil_q0=2.0 ** 52 + 1.0, oil_f_evap=1.0, f_max=1.0), dict(oil_q0=1.0),
        dict(q=0.3), dict(z=6000.0), dict(n_ts=top, n_light=top))
    names = list(inspect.signature(oil_kernels.oil_stage2_v1_column if column else
                                   oil_kernels.oil_stage2_v1_surface).parameters)
    rows = []
    for status, process, change in itertools.product((1.0, 6.0), processes, samples + oils):
        values = {**base, "status": status, **process, **change}
        rows.append(tuple(values[name] for name in names))
    return rows


def _oil_entrain_rows(ice: bool) -> List[Tuple[Any, ...]]:
    """The inputs of ``oil_entrain`` (``ice``: ``oil_entrain_ice``): the slick at the step start,
    in and after its release step, and other pairs; no, a common and a huge rate; a calm and a high
    sea in a deep and in a thin column; ice of 0 to 1 and a missing sample (0 beside ``ok = 0``)."""
    out = []
    for status0, reason0, g in ((6, 3, 100), (6, 3, 5), (6, 11, 100), (1, 0, 100), (0, 0, 100)):
        for rate in (0.0, 5.4e-4, 1e6):
            for hs in (0.0, 1.9, 100.0):
                for z_bot in (0.0, 2.0, 5000.0):
                    row = (status0, reason0, g, 5, rate, hs, 600.0, 7, 0, 3, 37, 0.0, z_bot)
                    out += ([row + sample for sample in ((0.0, 0.0), (0.0, 1.0), (0.6, 1.0),
                                                         (1.0, 1.0))] if ice else [row])
    return out


def _oil_book_rows(column: bool, ice: bool) -> List[Tuple[Any, ...]]:
    """The inputs of the four ``oil_book_*`` kernels: every pair of a step start with every
    resolved pair, no droplet and no slick yet (all diameters 0), a droplet and a slick, a median
    outside the limits; a usable and an unusable sea state; ice samples as in the ramp; counters
    at 0 and near their largest value."""
    counts = ((0.0,) * 5, (2.0 ** 31 - 2.0,) * 5)
    pairs = ((1, 0), (2, 0), (3, 2), (6, 3), (6, 11))
    diameters = (((0.0, 0.0, 0.0), (3e-4, 9e-4, 0.025), (3e-4, 1e-9, 1e-6), (3e-4, 1.0, 0.025))
                 if column else ((),))
    samples = (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.6, 1.0, 1.0), (1.0, 1.0, 0.0))
               if ice else ((),))
    out = []
    for i, ((status0, reason0), (status, reason)) in enumerate(
            (a, b) for a in pairs for b in pairs):
        for d in diameters:
            for sample in samples:
                head = ((status0, reason0, status, reason, float(i % 2), *d, 7, 0, i, 100, 37,
                         0.4 * math.log(10.0)) if column else (status0, status))
                out += [head + sample + n for n in counts]
    return out


def _oil_record_rows(column: bool) -> List[Tuple[Any, ...]]:
    """The inputs of ``oil_stage2_v2_surface`` (``column``: ``oil_stage2_v2_column``): those of the
    kernels without a record, and invented oils with a flat and a steep viscosity, a density that
    does not change, that of the water and one above it; fresh, evaporated to the onset of the
    emulsion, past it and entirely; no water, some and the largest content; no emulsion possible,
    and a content of nearly 1; the emulsion switched off; a pour point above and below the
    water."""
    kernels = {False: (oil_kernels.oil_stage2_v1_surface, oil_kernels.oil_stage2_v2_surface),
               True: (oil_kernels.oil_stage2_v1_column, oil_kernels.oil_stage2_v2_column)}[column]
    v1, v2 = (list(inspect.signature(fn).parameters) for fn in kernels)
    oil = dict(oil_y=0.2, oil_rho=890.0, oil_mu=0.05, rho_a=1082.4, rho_b=-0.684, nu_a=2.67e-13,
               nu_k=5498.7, sigma_ow=0.0235, y_max=0.9, f_bull=0.1, pour_c=-11.5, emulsify=1.0)
    changes = (
        dict(nu_a=1e-6, nu_k=20.0), dict(nu_a=1e-22, nu_k=13500.0), dict(rho_a=990.0, rho_b=0.0),
        dict(rho_a=1026.9541113308146, rho_b=0.0, oil_y=0.0), dict(rho_a=1200.0, rho_b=0.0),
        dict(oil_f_evap=0.0, oil_y=0.0), dict(oil_f_evap=1.0, f_max=1.0, f_bull=1.0),
        dict(y_max=0.0, oil_y=0.0), dict(oil_y=0.9), dict(y_max=0.999, oil_y=0.999),
        dict(y_max=1e-3, oil_y=0.0, dt=86400.0), dict(emulsify=0.0), dict(f_bull=0.5),
        dict(pour_c=30.0), dict(u10=60.0, dt=86400.0), dict(temp=0.0, temp_ok=0.0),
        dict(u10=0.0, v10=0.0, u10_ok=0.0, v10_ok=0.0))
    rows = [{**dict(zip(v1, row)), **oil} for row in _oil_stage2_rows(column)]
    first = [rows[0], rows[len(rows) // 2]]                    # a droplet and a slick
    assert [row["status"] for row in first] == [1.0, 6.0]
    rows += [{**row, **change} for row in first for change in changes]
    return [tuple(row[name] for name in v2) for row in rows]


def _oil_fraction_rows(column: bool) -> List[Tuple[Any, ...]]:
    """The inputs of ``oil_stage2_v3_surface`` (``column``: ``oil_stage2_v3_column``): those of the
    kernels of a record, a droplet and a slick with fresh oil, oil without its light end, a residue
    alone, nothing left at all, fractions at the lowest and at the highest boiling points, a film of
    a micrometre over eleven days, a thick one, a short slick and a calm."""
    v2 = getattr(oil_kernels, f"oil_stage2_v2_{'column' if column else 'surface'}")
    v3 = getattr(oil_kernels, f"oil_stage2_v3_{'column' if column else 'surface'}")
    v2, v3 = (list(inspect.signature(fn).parameters) for fn in (v2, v3))
    cuts = [f"oil_c{i}" for i in range(1, 8)]
    oil = dict(w_res=0.4, tb_0=310.0, tb_step=45.0, volume0=1.2e-3, slick_diam_m=100.0,
               film_m=1e-3, **dict(zip(cuts, (0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1))))
    gone = dict.fromkeys(cuts, 0.0)
    changes = (
        dict.fromkeys(cuts[:3], 0.0), dict(gone, w_res=1.0), dict(gone, w_res=0.0),
        dict(w_res=0.0), dict(gone, oil_c7=5e-324, w_res=0.0), dict(tb_0=266.72, tb_step=10.0 / 7),
        dict(tb_0=640.71, tb_step=10.0 / 7), dict(film_m=1e-6, dt=1e6),
        dict(film_m=1e-6, dt=1e6, w_res=0.0), dict(film_m=10.0), dict(slick_diam_m=1.0),
        dict(u10=0.0, v10=0.0), dict(temp=0.0, temp_ok=0.0))
    rows = [{**dict(zip(v2, row)), **oil} for row in _oil_record_rows(column)]
    first = [rows[0], rows[len(rows) // 2]]
    assert [row["status"] for row in first] == [1.0, 6.0]
    rows += [{**row, **change} for row in first for change in changes]
    return [tuple(row[name] for name in v3) for row in rows]


#: the parameters each settling law of the buoyancy module reads, in the order of its kernels
_LAW_PARAMETERS = {
    **{law: ("a", "b", "c", "rho_p") for law in ("stokes", "cheng1997", "cheng2009", "zhiyao2008",
                                                 "francalanci2021")},
    "dietrich1982": ("a", "b", "c", "rho_p", "powers"),
    "maggi2013": ("a", "b", "c", "rho_p", "l_p", "delta_f", "gamma_f"),
    "waldschlager2019_symmetric": ("a", "b", "c", "rho_p", "is_fibre", "powers"),
    "waldschlager2019_original": ("a", "b", "c", "rho_p", "is_fibre", "powers"),
}


def _settle_rows(law: str, fixed: bool) -> List[Tuple[Any, ...]]:
    """The inputs of ``settle_<law>`` (``fixed``: ``settle_<law>_fixed``): the spheres, fragments
    and fibres, the excess densities and the waters of the seawater tables, in both conventions.
    With sampled water also both temperature offsets, layers of 1 mm to 100 m, the counters at 0
    and at their last step, a missing temperature, salinity or both (0.0, as the driver writes a
    missing sample) and a salinity below 0."""
    import itertools
    ref = seawater_reference
    waters = ((-2.5, 42.0, 0.0), (10.0, 35.0, 100.0), (40.0, 0.0, 6000.0))
    top = 2.0 ** 31 - 2.0
    rng = np.random.default_rng(5)
    rows = []

    def add(p, sample, z, teos, offset, layer_dz, counts):
        values = tuple(p[k] for k in _LAW_PARAMETERS[law])
        if fixed:
            rows.append((sample[0], sample[2], z) + values + (teos,))
        else:
            rows.append(sample + (z, 3600.0, layer_dz) + values + (teos, offset, 0.5) + counts)

    for size, (b, c, powers, fibre) in itertools.product(
            ref.SWEEP_SIZES, ((1.0, 1.0, 6.0, 0.0), (0.7, 0.25, 3.5, 0.0), (0.3, 0.3, 0.0, 1.0))):
        p = {"a": size, "b": b * size, "c": c * size, "powers": powers, "is_fibre": fibre,
             "l_p": min(1e-6, c * size), "delta_f": 2.4, "gamma_f": -0.01}
        for (t, s, z), delta, teos in itertools.product(waters, ref.SWEEP_DELTAS, (0.0, 1.0)):
            rho_w = float(ref.seawater_state(t, s, z, "teos10" if teos else "eos80")[2])
            p["rho_p"] = rho_w * (1.0 + delta)
            offset = 0.0 if fixed else float(rng.choice((0.0, 273.15)))
            add(p, (t + offset, 1.0, s, 1.0), z, teos, offset,
                float(rng.choice((1e-3, 1.0, 100.0))), (float(rng.choice((0.0, top))),) * 2)
        if not fixed:
            p["rho_p"] = 1380.0
            for sample, offset, teos in itertools.product(
                    ((0.0, 0.0, 35.0, 1.0), (10.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0),
                     (10.0, 1.0, -1.0, 1.0)), (0.0, 273.15), (0.0, 1.0)):
                add(p, sample, 100.0, teos, offset, 1e-3, (top, top))
    return rows
def _biofouling_rows(law: str, growth: str) -> List[Tuple[Any, ...]]:
    """The inputs of ``bf_<law>_<growth>``, one deviation at a time from a rising 0.1 mm sphere
    at the surface: the exponent ``x = lam h`` at the branch ends of ``phi1`` and above its clip
    (the loss rate ``m_a = -x`` alone, a step of 1 s); no biofilm and a very thick one, held and
    free, and on the bed; a density equal to the water's; no algae, negative algae and a zero denominator; each
    sample not valid (0.0, as the driver gives it) and a negative salinity; both conventions,
    kelvin, three sub-steps of a day, the smallest and the largest sphere, and the counters at
    the top of int32."""
    rho_w = kelp_seawater.state(20.0, 35.0, 0.0, 0.0)[0]
    base = dict(n_ode=1, dt=3600.0, z=0.0, layer_dz=5.0, on_bed=0.0, bf_a=1e9, bf_r_tot=1e-4,
                bf_rho_tot=920.0, bf_invalid_ts_steps=0.0, bf_invalid_bgc_steps=0.0,
                bf_layer_cross_steps=0.0, temp=20.0, temp_ok=1.0, salt=35.0, salt_ok=1.0,
                algae=1.0, algae_ok=1.0)
    if growth != "none":
        base.update(npp=0.5, npp_ok=1.0, npp_f=1.0 / 86400.0)
    if growth == "npp_denom":
        base.update(npp_denom=1.0, npp_denom_ok=1.0, denom_f=1.0)
    base.update(r_pl=1e-4, rho_pl=920.0, rho_bf=1388.0, v_a=2e-16, r_a=3.6278e-6,
                theta=4.0 * math.pi * 1e-8, m_a=0.39 / 86400.0, r20=0.1 / 86400.0, q10=2.0,
                gamma=2.0, mu_max=1.85 / 86400.0, eps=1.0, cells=12.011 / 2726e-9, z_top=0.0,
                temp_offset=0.0, teos10=0.0, algae_f=1.0, layer_fraction=0.5)
    if law == "dietrich1982":
        base.update(csf=1.0, powers=6.0)
    no_growth = {} if growth == "none" else {"npp": 0.0}
    top = 2.0 ** 31 - 2.0
    changes: List[Dict[str, float]] = [{}]
    changes += [dict(no_growth, dt=1.0, m_a=-x, r20=0.0)
                for y in (0.0, 1e-9, 1e-8, 0.3, 0.5, 0.7, 30.0, 31.0) for x in (y, -y)]
    changes += [{"bf_a": a, "z": z} for a in (0.0, 1e12, 1e14) for z in (0.0, 10.0)]
    changes += [{"bf_a": a, "on_bed": 1.0} for a in (1e9, 1e12)]
    changes += [{"z": 10.0}, {"rho_pl": rho_w, "bf_a": 0.0}, {"algae": 0.0}, {"algae": -0.1},
                {"temp": 0.0, "temp_ok": 0.0}, {"salt": 0.0, "salt_ok": 0.0}, {"salt": -1e-9},
                {"salt": 0.0}, {"algae": 0.0, "algae_ok": 0.0}, {"teos10": 1.0},
                {"temp": 293.15, "temp_offset": 273.15}, {"temp": -2.0}, {"temp": 35.0},
                {"n_ode": 3, "dt": 86400.0}, {"layer_dz": 1e-9},
                {"r_pl": 1e-7, "theta": 4.0 * math.pi * 1e-14, "bf_a": 1e14},
                {"r_pl": 1e-3, "theta": 4.0 * math.pi * 1e-6, "bf_a": 0.0},
                {"layer_dz": 1e-9, "algae": 0.0, "algae_ok": 0.0, "bf_invalid_ts_steps": top,
                 "bf_invalid_bgc_steps": top, "bf_layer_cross_steps": top},
                {"temp": 0.0, "temp_ok": 0.0, "bf_invalid_ts_steps": top}]
    if growth != "none":
        changes += [{"npp": 0.0, "npp_ok": 0.0}, {"npp": -0.3}, {"npp": 50.0},
                    {"npp": 1.0, "algae": 0.0}]
    if growth == "npp_denom":
        changes += [{"npp_denom": 0.0}, {"npp_denom": 0.0, "npp_denom_ok": 0.0},
                    {"npp_denom": -0.1}, {"npp_denom": 4.0}]
    return [tuple({**base, **change}.values()) for change in changes]
def _regulated_sinking_rows(law: str) -> List[Tuple[Any, ...]]:
    """``(dt, layer_dz, rs_s, two counters, din, din_ok, w_min, w_max, constants of the law, din_f,
    layer_fraction)``: the index at 0, at the floor and at 1; DIN below, at and above the depletion
    threshold 0.5, negative, and missing (the driver gives 0 with the flag 0); a cell that rises
    when replete; a step far longer than the time scales."""
    w_max, tau, s_floor = 1.1 / 86400.0, 90000.0, 1.0 / 101.0
    consts = {"relax": (tau, 1.95), "logistic": (tau, 0.5, 86400.0, s_floor)}[law]
    dins = ((0.0, 1.0), (-0.5, 1.0), (math.nextafter(0.5, 0.0), 1.0), (0.5, 1.0), (10.0, 1.0),
            (0.0, 0.0))
    return [(dt, dz, s, n, n, din, ok, w_min, w_max) + consts + (din_f, 0.5)
            for dt, dz in ((3600.0, 5.0), (86400.0, 0.1), (3.2e8, 500.0))
            for s in (0.0, s_floor, 0.3, 1.0)
            for din, ok in dins for n in (0.0, 2.0 ** 31 - 2.0)
            for w_min in (0.0, -2.0 / 86400.0) for din_f in (1.0, 1000.0)]


def _iceberg_drift_rows() -> List[Tuple[Any, ...]]:
    """The inputs of ``iceberg_drift``: every status; both hemispheres, the equator and the pole; a
    calm, a storm, a tiny wind, a missing one (0 beside ``ok = 0``) and one missing component; bergs
    of no size, of 1 m and of 100 km; no, a missing and a common column term."""
    gamma, c_water = 0.01865901325647753, 0.9
    winds = ((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), (10.0, 3.0, 1.0, 1.0),
             (-60.0, 60.0, 1.0, 1.0), (1e-9, 0.0, 1.0, 1.0), (8.0, 0.0, 1.0, 0.0))
    sizes = ((0.0, 0.0), (1.0, 1.0), (2000.0, 1500.0), (1e5, 1e5))
    columns = ((0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), (0.1, -0.2, 1.0, 1.0))
    return [(status, time_dir, lat, *column, *wind, *size, gamma, c_water)
            for status in (0.0, 1.0, 6.0, 7.0, 8.0) for time_dir in (1.0, -1.0)
            for lat in (-90.0, -65.0, 0.0, 65.0) for column in columns
            for wind in winds for size in sizes]


def _iceberg_lock_rows(strong: bool) -> List[Tuple[Any, ...]]:
    """The inputs of ``iceberg_lock`` (``strong``: ``iceberg_lock_strong``): both ends of the ramp
    and values beside them, a concentration above 1, every sample missing (0 beside ``ok = 0``),
    no ice, thin and very thick ice; bergs below, at and above the limit of the length, and no
    limit."""
    concs = ((0.0, 0.0), (0.0, 1.0), (_below(0.86), 1.0), (0.86, 1.0), (0.88, 1.0),
             (_below(0.9), 1.0), (0.9, 1.0), (1.0, 1.0), (1.01, 1.0))
    thick = ((0.0, 0.0), (0.0, 1.0), (0.5, 1.0), (50.0, 1.0)) if strong else ((),)
    lengths = ((0.0, 8e4), (_below(8e4), 8e4), (8e4, 8e4), (5e5, 8e4),
               (5e5, iceberg_kernels.NO_LIMIT))
    return [(*conc, uv, *h, *length) for conc in concs for uv in (0.0, 1.0) for h in thick
            for length in lengths]


def _iceberg_step_rows(two_d: bool) -> List[Tuple[Any, ...]]:
    """The inputs of ``iceberg_step`` (``two_d``: ``iceberg_step_2d``): drifting, aground and held
    bergs under every option of the melt; each sample missing (0 beside ``ok = 0``), kelvin, water
    at the freezing point, fresh water, a calm and a storm, concentrations of 0 to 1.01; a bed of
    unknown depth, above and below the keel; bergs that roll, melt out in the step, are of no size
    or hold no quantum; the largest masses and counts."""
    import itertools
    top = 2.0 ** 31 - 2.0
    ratio = 850.0 / 1025.0
    base = dict(
        dt=21600.0, status0=6.0, held=0.0, slid=0.0, z_top=0.0, depth_nn=4000.0, eta_nn=-0.5,
        u_start=0.1, v_start=-0.1, u_ref=0.05, v_ref=0.02, u_ref_ok=1.0, v_ref_ok=1.0,
        u_top=0.1, v_top=0.0,
        u_top_ok=1.0, v_top_ok=1.0, t_top=1.0, t_top_ok=1.0, t_keel=0.5, t_keel_ok=1.0,
        side_rate=0.004, side_ok=1.0, t_mean=0.6, t_mean_ok=1.0, s_top=34.0, s_top_ok=1.0,
        s_keel=34.4, s_keel_ok=1.0,
        s_mean=34.5, s_mean_ok=1.0, u10=9.0, v10=-3.0, u10_ok=1.0, v10_ok=1.0, conc=0.5,
        conc_ok=1.0, thick=0.5, thick_ok=1.0, all_masked=0.0, berg_length=1000.0, berg_width=800.0,
        berg_thickness=250.0, berg_draft=ratio * 250.0, berg_v0=2.0e8, berg_q0=170_000_000.0,
        berg_melt_basal=1000.0, berg_melt_side=10.0, berg_melt_erosion=5000.0, berg_calved=0.0,
        berg_n_capsized=0.0, berg_n_held=top, berg_n_slid=top, berg_n_locked=0.0,
        berg_n_no_wind=0.0, berg_n_no_water=top,
        berg_n_no_ice=0.0, berg_n_no_bed=top, ratio=ratio, q=1000.0, eps_c=0.9216801769605457,
        slip_floor=0.01, slip_background=0.0, cb=0.58, b1=7.62e-3, b2=1.29e-3, t_offset=0.0,
        decay=1.0, basal_keel=1.0, gate=1.0, three_eq=0.0, heat_transfer=1.1e-3,
        salt_transfer=3.1e-5, ice_temperature=-15.0, side_kind=0.0, england=0.0, basal_factor=1.0,
        side_factor=1.0, erosion_factor=1.0, capsize=1.0, grounding=1.0, lock_on=1.0,
        strength_on=1.0, lock_max_length_m=iceberg_kernels.NO_LIMIT)
    options = (
        {}, dict(basal_keel=0.0, side_kind=1.0), dict(side_kind=2.0), dict(england=1.0, gate=0.0),
        dict(decay=0.0), dict(capsize=0.0, grounding=0.0, lock_on=0.0),
        dict(t_offset=273.15, t_top=274.15, t_keel=273.65, t_mean=273.75, side_kind=2.0),
        dict(strength_on=0.0, slip_floor=0.0), dict(lock_max_length_m=999.0),
        dict(three_eq=1.0, gate=0.0, slip_background=0.03),
        dict(three_eq=1.0, gate=0.0, basal_keel=0.0, slip_floor=0.0, heat_transfer=1e-5,
             salt_transfer=0.1, ice_temperature=0.0, basal_factor=100.0),
        dict(basal_factor=0.0, side_factor=0.0, erosion_factor=0.0))
    unmelted = dict(berg_melt_basal=0.0, berg_melt_side=0.0, berg_melt_erosion=0.0)
    changes = [
        {}, dict(u_ref=0.0, v_ref=0.0, u_ref_ok=0.0, v_ref_ok=0.0), dict(v_ref=0.0, v_ref_ok=0.0),
        dict(u_top=0.0, v_top=0.0, u_top_ok=0.0, v_top_ok=0.0), dict(t_top=0.0, t_top_ok=0.0),
        dict(t_keel=0.0, t_keel_ok=0.0), dict(side_rate=0.0, side_ok=0.0),
        dict(t_mean=0.0, t_mean_ok=0.0), dict(s_top=0.0, s_top_ok=0.0),
        dict(s_mean=0.0, s_mean_ok=0.0), dict(s_keel=0.0, s_keel_ok=0.0),
        dict(u10=0.0, v10=0.0, u10_ok=0.0, v10_ok=0.0),
        dict(conc=0.0, conc_ok=0.0), dict(t_top=-1.8650023084471001),
        dict(t_top=-1.9, t_keel=-5.0, t_mean=-2.0), dict(t_top=30.0, t_keel=30.0, t_mean=30.0),
        dict(s_top=0.0, s_keel=0.0, s_mean=0.0), dict(u10=0.0, v10=0.0, u_top=0.0), dict(u10=60.0),
        dict(u_start=0.0, v_start=0.0, u_ref=0.0, v_ref=0.0), dict(conc=0.95, thick_ok=0.0),
        dict(conc=0.95, thick=1.2, eta_nn=0.5), dict(conc=0.89, thick=6.0),
        dict(conc=1.01, all_masked=1.0), dict(conc=0.0), dict(depth_nn=math.nan),
        dict(depth_nn=0.0, eta_nn=0.0), dict(depth_nn=205.0), dict(dt=86400.0), dict(dt=1.0),
        dict(berg_width=230.0), dict(berg_length=100.0, berg_width=90.0),
        dict(berg_length=1.0, berg_width=1.0, berg_thickness=0.01, berg_draft=ratio * 0.01),
        dict(berg_length=0.0, berg_width=0.0, berg_thickness=0.0, berg_draft=0.0),
        dict(berg_v0=0.0, berg_q0=0.0, **unmelted), dict(berg_q0=2.0 ** 53 - 1.0),
        dict(berg_q0=1.0, **unmelted), dict(berg_calved=9e7)]
    states = (dict(status0=6.0), dict(status0=7.0), dict(held=1.0), dict(slid=1.0))
    names = list(inspect.signature(iceberg_kernels.iceberg_step_2d if two_d else
                                   iceberg_kernels.iceberg_step).parameters)
    return [tuple({**base, **option, **change, **state}[name] for name in names)
            for option, change, state in itertools.product(options, changes, states)]


def _iceberg_breakup_rows() -> List[Tuple[Any, ...]]:
    """The inputs of ``iceberg_book_england``: a release, drifting and aground bergs and every end
    of the step; open water, ice at the limit and above it and no ice sample; draws from no piece to
    many; bergs below and above three pieces, wide and narrow, of no size, of one quantum and of the
    most quanta; the smallest and the largest mean number of pieces and size of a piece."""
    import itertools
    top = 2.0 ** 31 - 2.0
    base = dict(conc=0.0, conc_ok=1.0, seed=7, real_id=0, pid=0,
                module_id=iceberg_kernels.MODULE_ID, berg_length=3000.0, berg_width=2000.0,
                berg_thickness=250.0, berg_v0=1.5e9,
                berg_q0=1_275_000_000.0, berg_melt_basal=0.0, berg_melt_side=0.0,
                berg_melt_erosion=0.0, berg_calved=0.0, berg_n_grounded=0.0, berg_n_refloated=top,
                q=1000.0, frag=iceberg_kernels.fragment_factor(1e8, 1025.0), lam=4.0)
    ends = ((4.0, 6.0, 12.0), (6.0, 6.0, 12.0), (6.0, 7.0, 10.0), (7.0, 6.0, 12.0),
            (7.0, 7.0, 10.0), (6.0, 8.0, 6.0), (6.0, 3.0, 2.0))
    empty = dict(berg_length=0.0, berg_width=0.0, berg_thickness=0.0)
    changes = [
        {}, dict(conc=0.5), dict(conc=0.51), dict(conc=1.01), dict(conc=0.0, conc_ok=0.0),
        dict(berg_length=1150.0, berg_width=1100.0), dict(berg_length=1200.0, berg_width=600.0),
        dict(berg_length=5e5, berg_width=1.0), dict(berg_length=5e5, berg_width=5e5),
        dict(berg_thickness=1e-3),
        dict(berg_melt_basal=1e8, berg_melt_erosion=1e8, berg_calved=1e8),
        dict(berg_melt_basal=1_274_999_999.0), dict(berg_melt_basal=1_275_000_000.0, **empty),
        dict(berg_q0=2.0 ** 53 - 1.0), dict(berg_v0=0.0, berg_q0=0.0, **empty),
        dict(berg_width=0.0), dict(berg_thickness=0.0), dict(lam=1e-6), dict(lam=8.0),
        dict(frag=iceberg_kernels.fragment_factor(1e6, 1040.0)),
        dict(frag=iceberg_kernels.fragment_factor(1e10, 1000.0))]
    names = list(inspect.signature(iceberg_kernels.iceberg_book_england).parameters)
    return [tuple({**base, **change, "status0": status0, "status": status, "reason": reason,
                   "g": g}[name] for name in names)
            for change, (status0, status, reason), g in itertools.product(changes, ends, range(6))]


def _iceberg_foot_rows() -> List[Tuple[Any, ...]]:
    """The inputs of ``iceberg_book_huth``: the ends of the step of :func:`_iceberg_breakup_rows`;
    no foot, one of a few pieces and one of thousands; more eroded or more melted at the sides since
    the last step; bergs above and below three pieces on either side, of no size, of one quantum and
    of the most quanta; many bergs per particle; the smallest and the largest moduli."""
    import itertools
    top = 2.0 ** 31 - 2.0
    factors = iceberg_kernels.fragment_factor, iceberg_kernels.foot_factor
    base = dict(berg_length=3000.0, berg_width=2000.0, berg_thickness=250.0, berg_scale=1.0,
                berg_v0=1.5e9, berg_q0=1_275_000_000.0, berg_melt_basal=0.0, berg_melt_side=1e6,
                berg_melt_erosion=6e6, berg_calved=0.0, berg_foot_erosion=0.0, berg_foot_side=0.0,
                berg_n_grounded=0.0, berg_n_refloated=top, ratio=850.0 / 1025.0, rho=850.0,
                q=1000.0, frag=factors[0](1e7, 1025.0), foot=factors[1](1e7, 2.5e5, 850.0, 1025.0))
    ends = ((4.0, 6.0, 12.0), (6.0, 6.0, 12.0), (6.0, 7.0, 10.0), (7.0, 6.0, 12.0),
            (7.0, 7.0, 10.0), (6.0, 8.0, 6.0), (6.0, 3.0, 2.0))
    empty = dict(berg_length=0.0, berg_width=0.0, berg_thickness=0.0)
    changes = [
        {}, dict(berg_foot_erosion=6e6, berg_foot_side=1e6), dict(berg_melt_side=9e7),
        dict(berg_melt_basal=1e8, berg_calved=1e8), dict(berg_scale=500.0),
        dict(berg_width=650.0), dict(berg_width=600.0), dict(berg_length=640.0, berg_width=600.0),
        dict(berg_length=5e5, berg_width=1.0), dict(berg_length=5e5, berg_width=5e5),
        dict(berg_thickness=1e-3), dict(berg_melt_basal=1_267_999_999.0),
        dict(berg_melt_basal=1_268_000_000.0, **empty), dict(berg_q0=2.0 ** 53 - 1.0),
        dict(berg_v0=0.0, berg_q0=0.0, berg_scale=0.0, berg_melt_side=0.0, berg_melt_erosion=0.0,
             **empty), dict(berg_width=0.0), dict(berg_thickness=0.0),
        dict(frag=factors[0](1e6, 1040.0), foot=factors[1](1e6, 1e7, 801.0, 1001.0)),
        dict(frag=factors[0](1e10, 1001.0), foot=factors[1](1e10, 1e3, 919.0, 1001.0))]
    names = list(inspect.signature(iceberg_kernels.iceberg_book_huth).parameters)
    return [tuple({**base, **change, "status0": status0, "status": status, "reason": reason,
                   "berg_foot": foot}[name] for name in names)
            for change, (status0, status, reason), foot in itertools.product(
                changes, ends, (0.0, 1.5e5, 1e9))]


RULE3_INPUTS: Dict[str, List[Tuple[Any, ...]]] = {
    "tests._physics_settling.settling_velocity": _sediment_rows(),
    "tests._physics_drag.drag_velocity": _drag_rows(),
    "tests._physics_column.init_w": _speed_rows(),
    "tests._physics_column.init_w_column": _speed_rows(),
    "tests._physics_column.init_w_draw": _draw_rows(),
    "tests._physics_column.init_w_lognormal": [(m, s_ln) + row[1:] for row in _draw_rows()
                                               for m, s_ln in ((100.0 / 86400.0, 0.5),
                                                               (0.0, 0.0))],
    "tests._physics_column.w_term": [(w, d) for (w,) in _speed_rows() for d in (1.0, -1.0)],
    "tests._physics_column.echo_float": _speed_rows() + [(-179.5,), (3.1536e9,)],
    "tests._physics_column.echo_uint": [(0,), (1,), (2**53,), (2**64 - 1,)],
    "tests._physics_column.echo_term": _echo_term_rows(),
    "tests._physics_post.post_echo": [(code, reason, x) for code, x in _post_code_rows()
                                      for reason in (0, 3)],
    "tests._physics_post.post_input": _post_code_rows(),
    "tests._physics_post.post_draw": _post_draw_rows(),
    "tests._physics_post.post_two": [(code,) for code in (0, 1, 6, 8, -128, 127)],
    "tests._physics_post.post_reenter": _post_reenter_rows(),
    "tests._physics_post.post_reenter_g": [row + (g,) for row in _post_reenter_rows()
                                           for g in (0, 12, 2**64 - 1)],
    "tests._physics_post.post_reenter_fixed": [row[:4] for row in _post_reenter_rows()],
    "tests._physics_post.post_undeclared": [(code,) for code in (0, 1, 6, 8, -128, 127)],
    "tests._physics_post.post_surface": [(code, z_top) for code in (0, 1, 6, 8, -128, 127)
                                         for z_top in (0.0, 2.0)],
    "tests._physics_post.post_surface_bare": [(code,) for code in (0, 1, 6, 8, -128, 127)],
    "tests._physics_post.post_surface_deep": [(code, z_top) for code in (0, 1, 6, 8, -128, 127)
                                              for z_top in (0.0, 2.0)],
    "tests._physics_post.post_settle": [(code, z_bot) for code in (0, 1, 6, 8, -128, 127)
                                        for z_bot in (0.0, 2.0, 4000.0)],
    "tests._physics_post.post_settle_bare": [(code,) for code in (0, 1, 6, 8, -128, 127)],
    "tests._physics_post.post_settle_high": [(code, z_bot) for code in (0, 1, 6, 8, -128, 127)
                                             for z_bot in (0.0, 2.0, 4000.0)],
    "tests._physics_post.post_retire": [(code, reason) for code in (0, 1, 6, 8, -128, 127)
                                        for reason in (0, 3, -128, 127)],
    "tests._physics_post.post_negative_reason": [(code,) for code in (0, 1, 6, 8, -128, 127)],
    "tests._physics_post.post_negative_both": [(code,) for code in (0, 1, 6, 8, -128, 127)],
    "kelp.modules.buoyancy.init_w_constant": _speed_rows(),
    "kelp.modules.buoyancy.init_w_column": _speed_rows(),
    "kelp.modules.buoyancy.init_w_uniform": [(lo, hi) + row[1:] for row in _draw_rows()
                                             for lo, hi in ((0.0, 0.0), (-1e-3, 2e-3),
                                                            (-0.5, 10.0))],
    "kelp.modules.buoyancy.init_w_normal": [(mean, sd) + row[1:] for row in _draw_rows()
                                            for mean, sd in ((0.0, 0.0), (5e-4, 1e-3),
                                                             (-0.5, 10.0))],
    "kelp.modules.buoyancy.init_w_lognormal": [(m, s_ln) + row[1:] for row in _draw_rows()
                                               for m, s_ln in ((100.0 / 86400.0, 0.5),
                                                               (-1e-3, 2.0), (0.0, 0.0))],
    "kelp.modules.buoyancy.w_term": [(w, d) for (w,) in _speed_rows() for d in (1.0, -1.0)],
    "kelp.modules.buoyancy.reentrain": _reentrain_rows(),
    "kelp.modules.buoyancy.resuspend": _resuspend_rows(),
    "kelp.modules.buoyancy.resuspend_waves": _resuspend_waves_rows(),
    "kelp.modules.buoyancy.resuspend_sigma": _on_sigma(
        row for row in _resuspend_rows() if row[13] == 1.0e-3 and row[18] == 40),
    "kelp.modules.buoyancy.resuspend_waves_sigma": _on_sigma(_resuspend_waves_rows()),
    "kelp.modules.buoyancy.resuspend_terrain": _on_terrain(
        row for row in _resuspend_rows() if row[13] == 1.0e-3 and row[18] == 40),
    "kelp.modules.buoyancy.resuspend_waves_terrain": _on_terrain(_resuspend_waves_rows()),
    "kelp.modules.dvm.w_solar_switch": _dvm_solar_switch_rows(),
    "kelp.modules.dvm.w_isolume": _dvm_isolume_rows(),
    "kelp.modules.sea_ice.sea_ice_post": _sea_ice_rows(),
    "kelp.modules.sea_ice.sea_ice_lock": [(float(s), float(r)) for s in (-128, 1, 2, 4, 6, 8, 127)
                                          for r in (-128, 0, 3, 9, 11, 127)],
    "kelp.modules.sea_ice.sea_ice_init_state": [(0.0,), (7.0,), (2.0 ** 31 - 2.0,)],
    **{f"kelp.modules.sea_ice.sea_ice_two_state_post_{dim}{'_counts' if counts else ''}":
       _two_state_post_rows(dim == "2d") for dim in ("2d", "3d")
       for counts in (False, True)},
    **{f"kelp.modules.sea_ice.sea_ice_two_state_book{'_counts' if counts else ''}{tail}":
       _two_state_book_rows(counts, bool(tail), tail == "_diag_thick")
       for counts in (False, True) for tail in ("", "_diag", "_diag_thick")},
    "kelp.modules.sea_ice.sea_ice_pure_book": _pure_book_rows(False, False),
    "kelp.modules.sea_ice.sea_ice_pure_book_diag": _pure_book_rows(True, False),
    "kelp.modules.sea_ice.sea_ice_pure_book_diag_thick": _pure_book_rows(True, True),
    "kelp.modules.dvm.w_fixed_band": [row[:4] + b for row in _dvm_column_rows()[::4]
                                      for b in ((0.01, 0.005, 50.0, 80.0),
                                                (1e-5, 0.3, 400.0, 400.0))],
    "kelp.modules.dvm.chl_attenuation": [c + k for c in _chl_rows()
                                         for k in ((0.04, 0.03), (1e-6, 0.0), (2.0, 1.0))],
    "kelp.modules.dvm.w_isolume_field": _dvm_field_rows(chl=False),
    "kelp.modules.dvm.w_isolume_field_chl": _dvm_field_rows(chl=True),
    "kelp.modules.dvm.w_isolume_solar_chl": _dvm_solar_chl_rows(),
    "kelp.modules.dvm.dvm_phase_of": _dvm_phase_rows(),
    "kelp.modules.dvm.w_solar_switch_ice": _under_ice(_dvm_solar_switch_rows()[::5], 7),
    "kelp.modules.dvm.w_isolume_ice": _under_ice(_dvm_isolume_rows()[::5], 7),
    "kelp.modules.dvm.w_isolume_solar_chl_ice": _under_ice(_dvm_solar_chl_rows()[::7], 7),
    "kelp.modules.dvm.dvm_phase_of_ice": _under_ice(_dvm_phase_rows(), 3),
    "kelp.modules.windage.windage_2d_absolute": _windage_rows("surface", False),
    "kelp.modules.windage.windage_2d_relative": _windage_rows("surface", True),
    "kelp.modules.windage.windage_taper_absolute": _windage_rows("taper", False),
    "kelp.modules.windage.windage_taper_relative": _windage_rows("taper", True),
    "kelp.modules.windage.windage_surface_only_absolute": _windage_rows("surface_only", False),
    "kelp.modules.windage.windage_surface_only_relative": _windage_rows("surface_only", True),
    "kelp.modules.windage.init_wind_factor": [(0.0,), (0.03,), (0.1,)],
    "kelp.modules.stokes.stokes_phillips_zero": _stokes_profile_rows(),
    "kelp.modules.stokes.stokes_phillips_fail": _stokes_profile_rows(),
    "kelp.modules.stokes.stokes_exponential_zero": _stokes_profile_rows(),
    "kelp.modules.stokes.stokes_exponential_fail": _stokes_profile_rows(),
    "kelp.modules.stokes.stokes_monochromatic_zero": _stokes_profile_rows(),
    "kelp.modules.stokes.stokes_monochromatic_fail": _stokes_profile_rows(),
    "kelp.modules.stokes.stokes_surface_zero": _stokes_surface_rows(),
    "kelp.modules.stokes.stokes_surface_fail": _stokes_surface_rows(),
    "kelp.modules.stokes.stokes_wind_fraction": [
        (td, u, v, uok, vok, c) for td in (1.0, -1.0)
        for u, v, uok, vok in ((8.0, 6.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), (8.0, 6.0, 1.0, 0.0),
                               (0.0, 0.0, 1.0, 1.0))
        for c in (0.015, 0.03)],
    "kelp.modules.bgc_traits.bgc_draw_m0": [
        (seed, real_id, pid, g, 38, median, sigma)
        for seed, real_id, pid, g in ((20261214, 0, 0, 0), (0, 0, 0, 0), (2**64 - 1,) * 4)
        for median, sigma in ((0.1 / 86400.0, 0.5), (1e-6, 0.0))],
    "kelp.modules.bgc_traits.bgc_decay_plain": [
        (3600.0, n, m0) for n in _BGC_WEIGHTS for m0 in (0.0, 1e-6, 1.0, 1e300)],
    "kelp.modules.bgc_traits.bgc_decay_q10": _bgc_q10_rows(),
    "kelp.modules.bgc_traits.bgc_decay_field": _bgc_field_rows(),
    "kelp.modules.bgc_traits.bgc_retire": [
        (status0, n, 10.0) for status0 in (0, 1, 2, 5, 6, 7, 8)
        for n in (0.0, _below(10.0), 10.0, 1e6)],
    "kelp.modules.oil.oil_init_status": [()],
    "kelp.modules.oil.oil_init_q0": _oil_mass_rows(),
    "kelp.modules.oil.oil_init_mass": _oil_mass_rows(),
    "kelp.modules.oil.oil_init_rho": [(880.0,), (600.1,), (1099.9,)],
    "kelp.modules.oil.oil_init_mu": [(1e-6,), (0.05,), (1e3,)],
    "kelp.modules.oil.oil_wind_drag": _oil_drag_rows(),
    "kelp.modules.oil.oil_ice_lock": _oil_lock_rows(),
    "kelp.modules.oil.oil_stage2_v1_surface": _oil_stage2_rows(False),
    "kelp.modules.oil.oil_stage2_v1_column": _oil_stage2_rows(True),
    "kelp.modules.oil.oil_w_term": [(w, td) for w in (0.0, -0.02, 1e-3) for td in (1.0, -1.0)],
    "kelp.modules.oil.oil_entrain": _oil_entrain_rows(False),
    "kelp.modules.oil.oil_entrain_ice": _oil_entrain_rows(True),
    "kelp.modules.oil.oil_book_surface": _oil_book_rows(False, False),
    "kelp.modules.oil.oil_book_surface_ice": _oil_book_rows(False, True),
    "kelp.modules.oil.oil_book_column": _oil_book_rows(True, False),
    "kelp.modules.oil.oil_book_column_ice": _oil_book_rows(True, True),
    "kelp.modules.oil.oil_stage2_v2_surface": _oil_record_rows(False),
    "kelp.modules.oil.oil_stage2_v2_column": _oil_record_rows(True),
    "kelp.modules.oil.oil_stage2_v3_surface": _oil_fraction_rows(False),
    "kelp.modules.oil.oil_stage2_v3_column": _oil_fraction_rows(True),
    "kelp.modules.stokes.count_missing": [
        (n, status, reason, ok) for n in (0.0, 5.0, 2.0 ** 31 - 2.0)
        for status, reason in ((1.0, 0.0), (6.0, 3.0), (6.0, 11.0), (-128.0, 127.0))
        for ok in (0.0, 1.0)],
    "kelp.modules.tides.add_tide": [
        (td, u, v, uok, vok) for td in (1.0, -1.0)
        for u, v, uok, vok in ((0.5, -0.2, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.3, 1.0, 0.0))],
    "kelp.modules.tides.keep_share": [
        (z, dt, td, rate, sink, *ok) for z in (0.0, 1e-3, 5000.0) for dt in (1.0, 3600.0) for td in (1.0, -1.0)
        for rate, sink, *ok in ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 1.0), (1e-4, 0.0, 1.0, 1.0), (-1e-4, 0.0, 1.0, 1.0),
                                (0.0, -0.02, 1.0, 1.0), (1e-4, -0.02, 1.0, 1.0), (1e-4, 0.02, 1.0, 0.0))],
    "kelp.modules.tides.count_missing": [
        (n, status, reason, ok) for n in (0.0, 5.0, 2.0 ** 31 - 2.0)
        for status, reason in ((1.0, 0.0), (6.0, 3.0), (6.0, 11.0), (-128.0, 127.0))
        for ok in (0.0, 1.0)],
    "kelp.modules.regulated_sinking.rs_relax": _regulated_sinking_rows("relax"),
    "kelp.modules.regulated_sinking.rs_logistic": _regulated_sinking_rows("logistic"),
    "kelp.modules.regulated_sinking.rs_w_term": [(w, d) for (w,) in _speed_rows()
                                                 for d in (1.0, -1.0)],
    "kelp.modules.iceberg.iceberg_init_status": [()],
    "kelp.modules.iceberg.iceberg_init_longer": [(300.0, 500.0), (500.0, 300.0), (1.0, 1.0)],
    "kelp.modules.iceberg.iceberg_init_shorter": [(300.0, 500.0), (500.0, 300.0), (1.0, 1.0)],
    "kelp.modules.iceberg.iceberg_init_value": [(0.0,), (250.0,), (1e6,)],
    "kelp.modules.iceberg.iceberg_init_draft": [(0.0, 0.83), (250.0, 850.0 / 1025.0)],
    "kelp.modules.iceberg.iceberg_init_volume": [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0),
                                                 (5e5, 5e5, 1000.0)],
    "kelp.modules.iceberg.iceberg_init_quanta": [
        (0.0, 1.0, 850.0, 1000.0), (2.0e8, 1.0, 850.0, 1000.0), (10.0, 3.0, 850.0, 1000.0),
        (2.5e14, 1.0, 850.0, 1000.0)],
    "kelp.modules.iceberg.iceberg_init_mass": [(0.0, 1000.0), (2.0 ** 53 - 1.0, 1000.0)],
    "kelp.modules.iceberg.iceberg_drift": _iceberg_drift_rows(),
    "kelp.modules.iceberg.iceberg_lock": _iceberg_lock_rows(False),
    "kelp.modules.iceberg.iceberg_lock_strong": _iceberg_lock_rows(True),
    "kelp.modules.iceberg.iceberg_step": _iceberg_step_rows(False),
    "kelp.modules.iceberg.iceberg_step_2d": _iceberg_step_rows(True),
    "kelp.modules.iceberg.iceberg_no_map": [(z, ok, n) for z in (0.0, 10.0) for ok in (0.0, 1.0)
                                            for n in (0.0, 2.0 ** 31 - 2.0)],
    "kelp.modules.iceberg.iceberg_no_map_2d": [(ok, n) for ok in (0.0, 1.0)
                                               for n in (0.0, 2.0 ** 31 - 2.0)],
    "kelp.modules.iceberg.iceberg_book": [
        (status0, *pair, n, m) for status0 in (4.0, 6.0, 7.0)
        for pair in ((6.0, 12.0), (7.0, 10.0), (8.0, 6.0), (3.0, 2.0))
        for n, m in ((0.0, 0.0), (2.0 ** 31 - 2.0,) * 2)],
    "kelp.modules.iceberg.iceberg_book_england": _iceberg_breakup_rows(),
    "kelp.modules.iceberg.iceberg_book_huth": _iceberg_foot_rows(),
}

RULE3_INPUTS.update((f"kelp.modules.biofouling.bf_{law}_{growth}", _biofouling_rows(law, growth))
                    for law in ("dietrich1982", "stokes", "cheng2009")
                    for growth in ("none", "npp", "npp_denom"))
RULE3_INPUTS["kelp.modules.biofouling.bf_w_term"] = [
    (w, time_dir) for w in (-0.02, 0.0, 0.1) for time_dir in (1.0, -1.0)]

#: the kernels whose rows carry the edge cases of a particle's size and density
_SEDIMENT_KEYS = ("tests._physics_settling.settling_velocity", "tests._physics_drag.drag_velocity")

RULE3_INPUTS.update((f"kelp.api.seawater.{name}", rows)
                    for name, rows in seawater_reference.sweep_rows().items())
RULE3_INPUTS.update((f"kelp.modules.buoyancy.settle_{law}{'_fixed' if fixed else ''}",
                     _settle_rows(law, fixed)) for law in _LAW_PARAMETERS for fixed in (False, True))
RULE3_INPUTS.update((f"kelp.modules.buoyancy.settle_{law}_bed",
                     [(status, w, *row) for status, w in ((1, 0.0), (7, 1.0e-3))
                      for row in _settle_rows(law, False)]) for law in _LAW_PARAMETERS)

# The functions check_module must reach from each module's KERNEL_FUNCTIONS.
CHECKED_FUNCTIONS = {
    "tests._physics_settling": {"settling_velocity"},
    "tests._physics_drag": {"drag_velocity", "_newton_body", "_f_and_df"},
    "kelp.api.seawater": set(kelp_seawater.KERNEL_NAMES) | {
        "_signed", "_dstar", "_stokes_scale", "_francalanci_shape", "_wald_coeffs", "_wald_guess",
        "_wald_newton"},
    "kelp.modules.biofouling": {
        "bf_w_term", "biofilm_geometry", "encounter_kernel", "phi1", "biofilm_substep", "loss_rate",
        "_rates_none", "_rates_npp", "_water", "_grow", "_finish"} | {
        name.format(law) for law in ("dietrich1982", "stokes", "cheng2009")
        for name in ("bf_{}_none", "bf_{}_npp", "bf_{}_npp_denom", "settle_{}", "_body_{}",
                     "_step_{}")},
}


# ---------------------------------------------------------------------------
# Enrolment
# ---------------------------------------------------------------------------


def _declares_kernels(tree: ast.Module) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in ("KERNEL_FUNCTIONS", "KernelSpec"):
            return True
        if isinstance(node, ast.Attribute) and node.attr == "KernelSpec":
            return True
        if isinstance(node, ast.alias) and node.name.split(".")[-1] == "KernelSpec":
            return True
    return False


def kernel_files_not_enrolled(src_dir: Path, enrolled: Sequence[str]) -> List[str]:
    """Files under ``<src_dir>/kelp/modules`` that define ``KERNEL_FUNCTIONS`` or name ``KernelSpec``
    and whose module is not in ``enrolled``."""
    base = src_dir / "kelp" / "modules"
    missing = []
    if not base.is_dir():
        return missing
    for path in sorted(base.rglob("*.py")):
        parts = path.relative_to(src_dir).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = ".".join(parts)
        if _declares_kernels(ast.parse(path.read_text(encoding="utf-8"))) and name not in enrolled:
            missing.append(f"{path.relative_to(src_dir).as_posix()} ({name})")
    return missing


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _namespace(source: str) -> Dict[str, Any]:
    namespace: Dict[str, Any] = {"__name__": "kelp_ast_snippet"}
    exec(compile(source, "<snippet>", "exec"), namespace)
    return namespace


def _check_snippet(source: str, kernels: Sequence[str] = ("k",)) -> List[str]:
    source = textwrap.dedent(source)
    return check_source(source, _namespace(source), kernels, filename="<snippet>")


def _load_from(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_HEADER = "from kelp.api import ops\n"

# (id, snippet, rule, a fragment of the construct the one finding names)
RULE_CASES = [
    # rule 1: ops only
    ("math_call", "import math\ndef k(x):\n    return math.sqrt(x)\n", 1, "call of math.sqrt"),
    ("numpy_call", "import numpy as np\ndef k(x):\n    return np.exp(x)\n", 1, "call of np.exp"),
    ("builtin_abs", "def k(x):\n    return abs(x)\n", 1, "call of abs"),
    ("builtin_float", "def k(x):\n    return float(x)\n", 1, "call of float"),
    ("unknown_op", "def k(x):\n    return ops.sinh(x)\n", 1, "ops.sinh is not in ops.KERNEL_NAMES"),
    ("ops_attribute", "def k(x):\n    return x + ops.MATH_NAMES[0]\n", 1, "ops.MATH_NAMES is not in"),
    ("power", "def k(x):\n    return x ** 2\n", 1, "operator **"),
    ("modulo", "def k(x):\n    return x % 2.0\n", 1, "operator %"),
    ("floor_division", "def k(x):\n    return x // 2.0\n", 1, "operator //"),
    ("augmented_power", "def k(x):\n    x **= 2.0\n    return x\n", 1, "operator **"),
    ("invert", "def k(x):\n    return ~x\n", 1, "operator ~"),
    ("is", "def k(x, y):\n    return ops.select(x is y, x, y)\n", 1, "operator is"),
    ("in", "def k(x, t):\n    return ops.select(x in t, x, 0.0)\n", 1, "operator in"),
    ("attribute", "def k(x):\n    return x.real\n", 1, "attribute x.real"),
    ("range_call", "def k(x):\n    return ops.select(range(3), x, 0.0)\n", 1, "range outside a for header"),
    # rule 2: no control flow on values
    ("if", "def k(x):\n    if x > 0.0:\n        y = x\n    else:\n        y = -x\n    return y\n", 2,
     "if statement"),
    ("conditional_expression", "def k(a, b, c):\n    return a if c else b\n", 2, "conditional expression"),
    ("while", "def k(x):\n    while x > 1.0:\n        x = x / 2.0\n    return x\n", 2, "while loop"),
    ("try", "def k(x):\n    try:\n        y = x\n    finally:\n        y = 0.0\n    return y\n", 2,
     "try statement"),
    ("and", "def k(a, b):\n    return ops.select(a > 0.0 and b > 0.0, a, b)\n", 2, "and"),
    ("or", "def k(a, b):\n    return ops.select(a > 0.0 or b > 0.0, a, b)\n", 2, "or"),
    ("not", "def k(a, b):\n    return ops.select(not a > 0.0, a, b)\n", 2, "not"),
    ("chained_comparison", "def k(a, b, c):\n    return ops.select(a < b < c, a, b)\n", 2, "chained comparison"),
    ("early_return", "def k(x):\n    for _ in range(3):\n        return x\n    return x\n", 2,
     "return before the end"),
    ("assert", "def k(x):\n    assert x\n    return x\n", 2, "assert"),
    ("break", "def k(x):\n    for _ in range(3):\n        break\n    return x\n", 2, "break"),
    # rule 4: loops
    ("range_of_parameter", "def k(x, n):\n    for i in range(n):\n        x = x + 1.0\n    return x\n", 4,
     "for over range(n)"),
    ("range_of_float_constant", "N = 2.0\ndef k(x):\n    for i in range(N):\n        x = x + 1.0\n    return x\n", 4,
     "for over range(N)"),
    ("for_over_list", "def k(x):\n    for i in [1, 2]:\n        x = x + 1.0\n    return x\n", 4,
     "for over [1, 2]"),
    ("for_else", "def k(x):\n    for i in range(2):\n        x = x + 1.0\n    else:\n        x = 0.0\n    return x\n",
     4, "for ... else"),
    ("fori_lambda", "def k(x):\n    return ops.fori_loop(0, 3, lambda i, c: c, x)\n", 4, "ops.fori_loop body"),
    ("fori_one_parameter", "def _b(c):\n    return c\ndef k(x):\n    return ops.fori_loop(0, 3, _b, x)\n", 4,
     "ops.fori_loop body _b"),
    # rule 5: no allocation, I/O or global state
    ("list_display", "def k(x):\n    return [x]\n", 5, "list display"),
    ("dict_display", "def k(x):\n    y = {}\n    return x\n", 5, "dict display"),
    ("comprehension", "def k(x):\n    y = [x for _ in range(2)]\n    return x\n", 5, "comprehension"),
    ("subscript_store", "def k(t, x):\n    t[0] = x\n    return x\n", 5, "store into a subscript"),
    ("subscript_by_value", "def k(t, i):\n    return t[i]\n", 5, "subscript [i]"),
    ("global", "T = 1.0\ndef k(x):\n    global T\n    return x\n", 5, "global"),
    ("shadowed_range", "def range(n):\n    return (5,)\n\ndef k(x):\n    for i in range(3):\n"
                       "        x = x + 1.0\n    return x\n", 4, "for over range(3)"),
    ("module_array", "import numpy as np\nTABLE = np.zeros(3)\ndef k(x):\n    return x + TABLE[0]\n", 5,
     "load of TABLE"),
    ("module_constant_from_call", "import math\nC = math.pi\ndef k(x):\n    return x * C\n", 5, "load of C"),
    ("module_string", "NAME = 'a'\ndef k(x):\n    return ops.select(NAME, x, 0.0)\n", 5, "load of NAME"),
    ("string_constant", "def k(x):\n    y = 'a'\n    return x\n", 5, "string or bytes constant"),
    ("keyword_argument", "def k(x):\n    return ops.clip(x, lo=0.0, hi=1.0)\n", 5, "keyword argument"),
    ("default_argument", "def k(x, y=1.0):\n    return x + y\n", 5, "default argument"),
    ("star_args", "def k(*xs):\n    return 0.0\n", 5, "*args"),
    ("keyword_only", "def k(x, *, y):\n    return x + y\n", 5, "keyword-only parameter"),
    ("lambda", "def k(x):\n    f = lambda: x\n    return x\n", 5, "lambda"),
    ("nested_def", "def k(x):\n    def g():\n        return 0.0\n    return x\n", 5, "nested def"),
    ("import_inside", "def k(x):\n    import math\n    return x\n", 5, "import inside a function"),
    ("walrus", "def k(x):\n    return (y := x)\n", 5, "assignment expression"),
    ("decorator", "import functools\n" "@functools.cache\ndef k(x):\n    return x\n", 5, "decorator"),
]


ALLOWED_SNIPPETS = {
    # Every allowed form at once.
    "kernel_forms": ("""\
        from kelp.api import ops

        N = 3
        TWO_PI = 2.0 * 3.141592653589793
        EPS = 1.0 - 2.0 ** -51
        NEG = -0.5
        STEP = +N // 2 % 5
        ON = True


        def _helper(x, y):
            return x * TWO_PI + y, x - y


        def _body(i, carry):
            a, b = carry
            s, t = _helper(a, b)
            return (s * EPS, -t)


        def kernel(a, b, x, y, n):
            \"\"\"A docstring is not a string constant of the body.\"\"\"
            c = ops.fori_loop(0, N, _body, (a, b))[0]
            d = ops.fori_loop(1, n, _body, (a, b))[1]
            for _ in range(N):
                c = c + NEG
            for j in range(1, 4):
                c = c * +1.0 + STEP
            keep = (a > 0.0) & (b > 0.0) | (x != y)
            w = ops.select(keep, x, y)
            w = ops.select((a > 0) & (b > 0), w, -w)
            c += w - d
            return c, -w, ops.select(ON, 1, 0)
        """, ("kernel",)),
    # The style of the buoyancy kernels: draws, tuple unpacking of a uniform
    # pair, & of comparisons, integer select, a tuple return, the other spelling
    # of the ops import.
    "buoyancy_style": ("""\
        import kelp.api.ops as ops


        def init_w_constant(value):
            return value


        def init_w_uniform(low, high, seed, real_id, pid, release_g, module_id):
            u = ops.rng_uniform01(seed, real_id, pid, release_g, ops.comp_code(0, 0, module_id))
            return low + (high - low) * u


        def init_w_normal(mean, sd, seed, real_id, pid, release_g, module_id):
            return mean + sd * ops.rng_normal(seed, real_id, pid, release_g, ops.comp_code(0, 0, module_id))


        def init_w_lognormal(median, sigma_ln, seed, real_id, pid, release_g, module_id):
            return median * ops.exp(sigma_ln * ops.rng_normal(seed, real_id, pid, release_g,
                                                              ops.comp_code(0, 0, module_id)))


        def w_term(w_sink, time_dir):
            return w_sink * time_dir


        def reentrain(status0, reason0, z_top, z_bot, dt, tau, d1, d2, seed, real_id, pid, g, module_id):
            u1, u2 = ops.rng_uniform_pair(seed, real_id, pid, g, ops.comp_code(0, 1, module_id))
            owned = (status0 == 6) & (reason0 == 3)
            fire = owned & (u1 < 1.0 - ops.exp(-dt / tau))
            a = ops.clip(d1, z_top, z_bot)
            b = ops.clip(d2, a, z_bot)
            return (ops.select(fire, 1, 0),
                    0,
                    a + (b - a) * u2)
        """, ("init_w_constant", "init_w_uniform", "init_w_normal", "init_w_lognormal", "w_term", "reentrain")),
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", PHYSICS_MODULES)
def test_enrolled_kernels_follow_the_rules(name):
    """Every enrolled physics module passes rules 1, 2, 4 and 5, its helpers included.

    Mutant: helpers not followed (``_Context.reach`` ignoring calls and the
    ``fori_loop`` body) -> the checked set of the drag module shrinks to
    ``{drag_velocity}``, red on the set assertion."""
    module = importlib.import_module(name)
    assert isinstance(module.KERNEL_FUNCTIONS, tuple) and module.KERNEL_FUNCTIONS
    assert check_module(module) == []
    if name in CHECKED_FUNCTIONS:
        assert checked_functions(module) == CHECKED_FUNCTIONS[name]


@pytest.mark.parametrize("case_id, snippet, rule, construct", RULE_CASES, ids=[c[0] for c in RULE_CASES])
def test_rule_cases(case_id, snippet, rule, construct):
    """Each refused construct gives exactly one finding, naming its rule and the construct.

    Mutant: the construct's branch removed from the checker (its table entry,
    its operator, its check) -> the case is accepted, or refused as an
    unsupported construct of another rule or wording: red."""
    findings = _check_snippet(_HEADER + snippet)
    assert len(findings) == 1, findings
    finding = findings[0]
    assert finding.startswith("<snippet>:"), finding
    assert f": rule {rule}: " in finding, finding
    assert construct in finding, finding


@pytest.mark.parametrize("snippet_id", sorted(ALLOWED_SNIPPETS))
def test_allowed_constructs(snippet_id):
    """The allowed forms give no finding: a tuple-carry ``fori_loop`` and its ``[0]``, ``range`` of a
    module int, ``&`` and ``|`` of comparisons in ``ops.select``, unary minus and plus, a helper,
    module constants built from literals (``**`` included), tuple unpacking and tuple returns, draws.

    Mutant: ``&`` refused (``ast.BitAnd`` moved from the allowed operators to
    the refused ones) -> both snippets red."""
    source, kernels = ALLOWED_SNIPPETS[snippet_id]
    assert _check_snippet(source, kernels) == []


def test_constants_shadowed_in_other_scopes():
    """A module constant stays a constant when a method of a class or another
    function of the module binds the same name locally; a ``global`` that
    rebinds it in a function body still disqualifies it.

    Mutant: the local stores of function and class bodies counted as module
    bindings -> red (``G`` and ``N_ITER`` refused).
    """
    source = (_HEADER + "G = 9.80665\nN_ITER = 3\n\n\n"
              "def k(d):\n    a = d\n    for i in range(N_ITER):\n        a = a * G\n    return a\n\n\n"
              "def other(x):\n    G = x + 1.0\n    return G\n\n\n"
              "class Settling:\n    def parse_config(self, raw):\n        G = raw\n"
              "        for N_ITER in range(2):\n            pass\n        return G\n")
    assert _check_snippet(source, ("k",)) == []
    rebound = source + "\n\ndef reset():\n    global G\n    G = 1.0\n"
    findings = _check_snippet(rebound, ("k",))
    assert len(findings) == 1 and "rule 5: load of G" in findings[0], findings


def test_comprehension_names_are_not_module_bindings():
    """A name bound only as the target of a module-level comprehension (or
    a lambda parameter) is local to it: ``range`` stays the builtin in a loop
    header and a constant of the same name stays a constant.

    Mutant: comprehension scopes walked as module scope -> red (rule 4 for
    ``range(2)`` and rule 5 for ``G``).
    """
    source = (_HEADER + "G = 9.80665\n_PAIRS = [range * 2 for range in (1, 2)]\n"
              "_F = lambda G: G\n_S = {G: 1 for G in (1, 2)}\n\n\n"
              "def k(x):\n    for i in range(2):\n        x = x + G\n    return x\n")
    assert _check_snippet(source, ("k",)) == []


def test_finding_format():
    """A finding reads ``<file>:<line> <function>: rule <n>: <construct>``, a helper's under its own name.

    Mutant: the line or the function of the finding taken from the kernel
    instead of the helper -> red."""
    source = _HEADER + "def _h(x):\n    return abs(x)\n\ndef k(x):\n    return _h(x)\n"
    findings = check_source(source, _namespace(source), ["k"], filename="phys.py")
    assert findings == ["phys.py:3 _h: rule 1: call of abs; valid: ops.<name>, a helper of the module"]


def test_kernel_must_be_a_top_level_function():
    """A kernel name that is not a top-level function of the source is a finding.

    Mutant: unknown kernel names skipped -> red."""
    findings = _check_snippet(_HEADER + "def k(x):\n    return x\n", ("k", "missing"))
    assert len(findings) == 1 and "missing: rule 1: kernel missing is not a top-level function" in findings[0]


def test_rule3_inputs_cover_every_kernel():
    """Every kernel of every enrolled module has a non-empty rule-3 table whose every row has as
    many values as the kernel has parameters; the sediment kernels' tables carry the edge rows.

    Mutants: a table entry removed, or the zero size left out -> red; a row of the wrong length
    for a kernel -> red."""
    functions = {}
    for name in PHYSICS_MODULES:
        module = importlib.import_module(name)
        functions.update((f"{name}.{fn.__name__}", fn) for fn in module.KERNEL_FUNCTIONS)
    assert set(functions) == set(RULE3_INPUTS)
    for key, rows in RULE3_INPUTS.items():
        assert rows, key
        n_params = functions[key].__code__.co_argcount
        assert all(len(row) == n_params for row in rows), key
    for key in _SEDIMENT_KEYS:
        rows = RULE3_INPUTS[key]
        assert len(rows) >= 150, key
        sizes = {row[0] for row in rows}
        assert {0.0, 1e-9, 1e-2} <= sizes, key
        assert any(row[1] == row[2] for row in rows), key       # rho_p = rho_w
        assert any(row[1] < row[2] for row in rows), key        # rho_p < rho_w
        assert any(row[1] > row[2] for row in rows), key


@pytest.mark.parametrize("key", sorted(RULE3_INPUTS))
def test_select_branches_finite(key, monkeypatch):
    """Rule 3 on the Python reference: every ``ops.select`` branch finite on every row.

    Mutant: the ``d_safe`` guard of ``tests._physics_settling`` replaced by
    ``d`` (a copy loaded from ``tmp_path``) -> red with ``ZeroDivisionError``
    at ``d = 0``; pinned by ``test_select_check_catches_unguarded_branches``."""
    module_name, function_name = key.rsplit(".", 1)
    function = getattr(importlib.import_module(module_name), function_name)
    check_select_branches(function, RULE3_INPUTS[key], monkeypatch)
    assert kelp_ops.select is not _finite_select  # restored


def test_select_check_catches_unguarded_branches(tmp_path, monkeypatch):
    """The rule-3 check is red on an unguarded settling kernel and on an infinite unselected branch.

    Mutant: ``_finite_select`` not checking the branches -> the second case
    green, red here; ``select`` not replaced -> the same."""
    original = (REPO_ROOT / "tests" / "_physics_settling.py").read_text(encoding="utf-8")
    guard = "d_safe = ops.select(pos, d_eq, 1.0)"
    assert original.count(guard) == 1
    path = tmp_path / "settling_unguarded.py"
    path.write_text(original.replace(guard, "d_safe = d_eq"), encoding="utf-8")
    unguarded = _load_from(path, "settling_unguarded")
    with pytest.raises(AssertionError, match="ZeroDivisionError"):
        check_select_branches(unguarded.settling_velocity,
                              RULE3_INPUTS["tests._physics_settling.settling_velocity"], monkeypatch)

    namespace = _namespace(_HEADER + "def k(x):\n    return ops.select(x < 1.0, x, x * 1e308)\n")
    with pytest.raises(AssertionError, match="branch of ops.select is not finite"):
        check_select_branches(namespace["k"], [(0.5,), (10.0,)], monkeypatch)
    check_select_branches(namespace["k"], [(1e-3,)], monkeypatch)  # finite both ways: green


def test_every_kernel_file_is_enrolled(tmp_path):
    """No file under ``src/kelp/modules`` declares kernels without being in ``PHYSICS_MODULES``.

    Mutant: the scan ignoring ``KERNEL_FUNCTIONS`` (or ``KernelSpec``) -> the
    tree copy below is green where it must be red."""
    assert kernel_files_not_enrolled(SRC_DIR, PHYSICS_MODULES) == []

    src = tmp_path / "src"
    modules = src / "kelp" / "modules"
    if (SRC_DIR / "kelp" / "modules").is_dir():
        shutil.copytree(SRC_DIR / "kelp" / "modules", modules)
    modules.mkdir(parents=True, exist_ok=True)
    (modules / "x.py").write_text("KERNEL_FUNCTIONS = ()\n", encoding="utf-8")
    (modules / "y").mkdir()
    (modules / "y" / "physics.py").write_text("from kelp.api import KernelSpec\n", encoding="utf-8")
    (modules / "z.py").write_text("VALUE = 1\n", encoding="utf-8")
    missing = kernel_files_not_enrolled(src, PHYSICS_MODULES)
    assert missing == ["kelp/modules/x.py (kelp.modules.x)", "kelp/modules/y/physics.py (kelp.modules.y.physics)"]
    enrolled = PHYSICS_MODULES + ("kelp.modules.x", "kelp.modules.y.physics")
    assert kernel_files_not_enrolled(src, enrolled) == []


def _configured_modules():
    """``(kernel module, configured module)`` of every module class whose kernels an enrolled
    physics module holds: the buoyancy module in each source and outcome pair, with
    re-entrainment, with the lift off the bed (one critical stress and one per particle,
    the current alone and with waves, on z-levels, on a sigma mesh and on layers that follow the
    bottom) and with each settling law (sampled and fixed water, a
    fibre without its roundness for the laws that take one), the test modules
    in each kernel choice, the sea-ice module with LANDFAST off and on (each gate), with the
    year class and with the diagnostics (with and without a thickness), and in two-state mode in
    2-D and 3-D with every choice of counts, diagnostics and thickness, LANDFAST on and the
    initial state ice, the windage module in every depth form, wind form and source of a 2-D and a
    3-D run, the Stokes module in each profile and ``on_missing`` form of a 3-D run, in both
    forms of a 2-D run and with the wind fraction (each after its ``for_run``), the
    super-individual module with a constant and a drawn rate, each with and without the
    temperature scaling, and with a rate field and the retirement, the oil module with fixed
    properties and with a record (past its parser), in 3-D and in 2-D, with wind drag and ice,
    the biofouling module with each law and form of the growth, and the regulated-sinking module
    with both laws, the iceberg module with every option set of ``tests/test_iceberg_config.py``."""
    from kelp.api import RunShape
    from kelp.modules import buoyancy
    from tests import _module_column, _physics_column
    out = []
    sources = ({"source": "constant", "value": 1e-3}, {"source": "seed_column", "column": 7},
               {"source": "uniform", "low": 0.0, "high": 1e-3},
               {"source": "normal", "mean": 0.0, "sd": 1e-3},
               {"source": "lognormal", "median": 1e-3, "sigma_ln": 0.5})
    for w_sink in sources:
        for surface, bed in (("clamp_alive", "clamp_alive"), ("to_surfaced", "to_retired")):
            out.append((buoyancy, buoyancy.Buoyancy.parse_config(
                {"w_sink": w_sink, "surface_outcome": surface, "bed_outcome": bed})))
    out.append((buoyancy, buoyancy.Buoyancy.parse_config(
        {"w_sink": sources[0], "surface_outcome": "to_surfaced", "bed_outcome": "to_retired",
         "reentrain": {"tau": 3600.0, "depth": [2.0, 3.2]}})))
    for value in (0.12, {"source": "seed_column", "column": 8}):
        for waves in (None, {"stream": "waves", "grain_diameter": value}):
            for vertical, way in (("z_level", {}), ("sigma", {"roughness": 4.0e-4}),
                                  ("terrain", {"roughness": 4.0e-4})):
                out.append((buoyancy, buoyancy.Buoyancy.parse_config(
                    {"w_sink": sources[0], "surface_outcome": "clamp_alive",
                     "bed_outcome": "to_settled", "resuspend": {
                         "critical_stress": value, "rate": 1.0e-3, "height": 1.0,
                         "waves": waves, **way}}).for_run(RunShape(vertical))))
    values = {"rho_p": 1380.0, "powers": 6.0, "l_p": 1e-6, "delta_f": 2.4, "gamma_f": -0.01,
              "is_fibre": 1.0}
    for law, names in _LAW_PARAMETERS.items():
        particle = {n: {"source": "constant", "value": values.get(n, 1e-3)} for n in names
                    if not (n == "powers" and "is_fibre" in names)}
        for water in ({"temp_var": "temp", "salt_var": "salt"},
                      {"fixed_water": {"temp": 10.0, "salt": 35.0}}):
            out.append((buoyancy, buoyancy.Buoyancy.parse_config(
                {"law": law, **water, "particle": particle, "surface_outcome": "clamp_alive",
                 "bed_outcome": "to_settled"})))
            out.append((buoyancy, buoyancy.Buoyancy.parse_config(
                {"law": law, **water, "particle": particle, "surface_outcome": "clamp_alive",
                 "bed_outcome": "to_settled", "resuspend": {
                     "critical_stress": 0.12, "rate": 1.0e-3, "height": 1.0}})))
    for raw in ({}, {"seed_column": 7}, {"draw": True}):
        out.append((_physics_column, _module_column.Sinker.parse_config(raw)))
    for raw in ({}, {"seed_column": None}):
        out.append((_physics_column, _module_column.ColumnEcho.parse_config(raw)))
    from kelp.modules import sea_ice
    for raw in ({}, {"year_class": True}, {"landfast": True},
                {"landfast": True, "landfast_gate": "none", "year_class": True},
                {"landfast": True, "landfast_gate": "depth", "depth_max": 10.0, "n_fast": 3},
                {"diagnostics": True}, {"diagnostics": True, "thickness_var": "h_ice"},
                {"diagnostics": True, "volume_var": "m_ice", "landfast": True}):
        out.append((sea_ice, sea_ice.SeaIce.parse_config(dict({"conc_var": "a_ice"}, **raw))))
    for vertical in ("2d", "z_level"):
        for counts in (False, True):
            for diagnostics in ({}, {"diagnostics": True},
                                {"diagnostics": True, "thickness_source": "volume"}):
                out.append((sea_ice, sea_ice.SeaIce.parse_config(
                    {"mode": "two_state", "stream": "ice", "counts": counts, "landfast": counts,
                     "initial_state": "ice" if counts else "water", **diagnostics}).for_run(
                         RunShape(vertical))))
    from kelp.modules import dvm
    switch = {"rule": "solar_switch", "w_down": 0.01, "day_band": [100.0, 150.0],
              "night_band": [0.0, 30.0]}
    out.append((dvm, dvm.DielMigration.parse_config(switch)))
    out.append((dvm, dvm.DielMigration.parse_config({**switch, "write_phase": True})))
    out.append((dvm, dvm.DielMigration.parse_config({"rule": "fixed_band", "w_down": 0.01,
                                                     "band": [50.0, 80.0]})))
    lights = ({"source": "solar", "i_zen": 1.0},
              {"source": "swr", "stream": "atmos", "units": "W m-2"},
              {"source": "par0", "stream": "atmos", "units": "umol m-2 s-1"})
    attenuations = ({"kind": "constant"}, {"kind": "chl", "stream": "bgc"})
    for light in lights:
        for attenuation in attenuations:
            out.append((dvm, dvm.DielMigration.parse_config(
                {"rule": "isolume", "w_down": 0.01, "i_pref": 1e-3, "light": light,
                 "attenuation": attenuation})))
    from kelp.modules import windage
    for vertical in ("2d", "z_level"):
        for depth in (0.1, "surface_only"):
            for relative in (False, True):
                for factor in (0.03, {"source": "seed_column", "column": 7}):
                    raw = {"stream": "atmos", "wind_factor": factor, "depth": depth,
                           "relative_wind": relative}
                    out.append((windage, windage.Windage.parse_config(raw).for_run(
                        RunShape(vertical))))
    from kelp.modules import stokes
    deep, flat = RunShape("z_level"), RunShape("2d")
    for profile in ("phillips", "exponential", "monochromatic"):
        for on_missing in ("zero", "fail"):
            out.append((stokes, stokes.Stokes.parse_config(
                {"stream": "waves", "profile": profile, "on_missing": on_missing}).for_run(deep)))
    for on_missing in ("zero", "fail"):
        out.append((stokes, stokes.Stokes.parse_config(
            {"stream": "waves", "on_missing": on_missing}).for_run(flat)))
    out.append((stokes, stokes.Stokes.parse_config(
        {"stream": "atmos", "source": "wind_fraction", "wind_fraction": 0.015}).for_run(flat)))
    from kelp.modules import bgc_traits
    for source in ({"m0": 1e-6}, {"m0_median": 1e-6, "m0_sigma_ln": 0.5}):
        for scaling in ({}, {"q10": 2.0, "t_ref": 10.0}):
            out.append((bgc_traits, bgc_traits.BgcTraits.parse_config({**source, **scaling})))
    for field in ({"rate_var": "mort"}, {"rate_stream": "bgc"}):
        out.append((bgc_traits, bgc_traits.BgcTraits.parse_config(
            {**field, "rate_units": "d-1", "retire_below": 10.0})))
    from kelp.modules import oil
    from kelp.modules.oil_record import Fractions
    plain = oil.Oil.parse_config({
        "rho_kgm3": 880.0, "mu_pas": 0.05, "sigma_ow": 0.022, "temp_var": "temp",
        "salt_var": "salt", "pct_d": 15.0, "f_max": 0.6, "atmos_stream": "atmos",
        "waves_stream": "waves", "ice_ramp": True, "ice_stream": "ice"})
    out += [(oil, oil.Oil({**plain.settings, "ice_ramp": False}).for_run(shape))
            for shape in (deep, flat)]
    record = oil.Oil({**plain.settings, "record": "medium.json", "emulsification": True})
    fractions = oil.Oil(
        {**record.settings, "evaporation": "fractions", "film_m": 1e-3, "f_max": None,
         "pct_d": None, "slick_diam_m": 100.0, "write_fractions": False},
        record=types.SimpleNamespace(
            fractions=Fractions(310.0, 45.0, (0.1,) * 7, 0.3, 350.0, False)))
    out += [(oil, module.for_run(shape)) for module in (plain, record, fractions)
            for shape in (deep, flat)]
    from kelp.modules import biofouling, regulated_sinking
    ends = {"surface_outcome": "clamp_alive", "bed_outcome": "to_settled"}
    sphere = {"r_pl": 1e-4, "rho_pl": 920.0, "algae_vars": ["DiaC"], **ends}
    for law in biofouling.LAWS:
        for growth in ({"growth": "none"}, {"npp_vars": ["NPPd3D"]},
                       {"npp_vars": ["NPPd3D"], "npp_denom_vars": ["PhyC"]}):
            out.append((biofouling, biofouling.Biofouling.parse_config(
                {**sphere, "law": law, **growth})))
    for law in regulated_sinking.LAWS:
        out.append((regulated_sinking, regulated_sinking.RegulatedSinking.parse_config(
            {"law": law, **ends})))
    from tests.test_iceberg_config import SETS
    from tests.test_iceberg_config import module as iceberg_module
    out += [(iceberg_kernels, iceberg_module(shape, **change))
            for shape, change, *_declared in SETS.values()]
    return out


def test_kernels_name_only_kernel_functions():
    """Every ``kernels()`` and ``kernels_under_ice()`` of a configured module names only
    functions of its physics module's ``KERNEL_FUNCTIONS`` (the functions the rules above check), and together the configurations
    reach every one of them.

    Mutant: a buoyancy kernel bound to a function outside ``KERNEL_FUNCTIONS`` (e.g. its
    ``w_term`` replaced by a lambda) -> red."""
    reached = {}
    for physics, module in _configured_modules():
        allowed = physics.KERNEL_FUNCTIONS
        ice = getattr(module, "kernels_under_ice", tuple)()
        for spec in (*module.kernels(), *ice):
            assert any(spec.function is fn for fn in allowed), (physics.__name__, spec)
            reached.setdefault(physics.__name__, set()).add(spec.function.__name__)
    from kelp.modules import buoyancy, dvm, sea_ice
    assert reached["kelp.modules.buoyancy"] == {fn.__name__ for fn in buoyancy.KERNEL_FUNCTIONS}
    # chl_attenuation is a helper of the chlorophyll kernels, listed for the rules
    assert reached["kelp.modules.dvm"] == ({fn.__name__ for fn in dvm.KERNEL_FUNCTIONS}
                                           - {"chl_attenuation"})
    assert reached["kelp.modules.sea_ice"] == {fn.__name__ for fn in sea_ice.KERNEL_FUNCTIONS}
    from kelp.modules import windage
    assert reached["kelp.modules.windage"] == {fn.__name__ for fn in windage.KERNEL_FUNCTIONS}
    from kelp.modules import stokes
    assert reached["kelp.modules.stokes"] == {fn.__name__ for fn in stokes.KERNEL_FUNCTIONS}
    from kelp.modules import bgc_traits
    assert reached["kelp.modules.bgc_traits"] == {fn.__name__
                                                  for fn in bgc_traits.KERNEL_FUNCTIONS}
    from kelp.modules import oil
    assert reached["kelp.modules.oil"] == {fn.__name__ for fn in oil.KERNEL_FUNCTIONS}
    from kelp.modules import biofouling, regulated_sinking
    for physics in (biofouling, regulated_sinking, iceberg_kernels):
        assert reached[physics.__name__] == {fn.__name__ for fn in physics.KERNEL_FUNCTIONS}


@pytest.mark.parametrize("spelling, n_findings", [
    ("from kelp.api import ops\n", 0),
    ("import kelp.api.ops as ops\n", 0),
    ("import types\nfrom kelp.api import ops as _real\n"
     "ops = types.SimpleNamespace(**{n: getattr(_real, n) for n in _real.KERNEL_NAMES})\n", 1),
], ids=["from_import", "import_as", "namespace"])
def test_ops_binding_checked(tmp_path, spelling, n_findings):
    """The module's ``ops`` must be ``kelp.api.ops`` itself; both import spellings are accepted.

    Mutant: the binding check removed -> the namespace case gives no finding, red."""
    path = tmp_path / "phys_ops_binding.py"
    path.write_text(spelling + "\n\ndef k(x):\n    return ops.sqrt(x)\n\n\nKERNEL_FUNCTIONS = (k,)\n",
                    encoding="utf-8")
    module = _load_from(path, "phys_ops_binding")
    findings = check_module(module)
    assert len(findings) == n_findings, findings
    if n_findings:
        line = spelling.count("\n")
        assert f"phys_ops_binding.py:{line} <module>: rule 1: ops is SimpleNamespace, not kelp.api.ops" \
            in findings[0], findings


@pytest.mark.parametrize("spelling, n_findings, bound", [
    ("from kelp.api import seawater\n", 0, None),
    ("import kelp.api.seawater as seawater\n", 0, None),
    ("import kelp.api.seawater\n", 1, "NoneType"),
    ("import types\nfrom kelp.api import seawater as _real\n"
     "seawater = types.SimpleNamespace(**{n: getattr(_real, n) for n in _real.KERNEL_NAMES})\n",
     1, "SimpleNamespace"),
], ids=["from_import", "import_as", "other_name", "namespace"])
def test_seawater_spellings(tmp_path, spelling, n_findings, bound):
    """The module's ``seawater`` must be ``kelp.api.seawater`` itself; both import spellings are
    accepted, a module that binds it under another name or to a stand-in is not.

    Mutant: the binding check of ``seawater`` removed -> the last two cases give no finding, red."""
    path = tmp_path / "phys_seawater_binding.py"
    path.write_text(spelling + "\n\ndef k(t):\n    return seawater.mu_water(t)\n\n\n"
                    "KERNEL_FUNCTIONS = (k,)\n", encoding="utf-8")
    findings = check_module(_load_from(path, "phys_seawater_binding"))
    assert len(findings) == n_findings, findings
    if n_findings:
        line = spelling.count("\n") if bound == "SimpleNamespace" else 1
        assert (f"phys_seawater_binding.py:{line} <module>: rule 1: seawater is {bound}, "
                "not kelp.api.seawater") in findings[0], findings


@pytest.mark.parametrize("expression, finding", [
    ("seawater.state(x, 35.0, 0.0, 0.0)[0]", None),
    ("seawater.w_stokes(x, 1.0, 1e-6)", None),
    ("x + seawater.T_SAFE", None),
    ("seawater.temp_offset(x)", "seawater.temp_offset is not in seawater.KERNEL_NAMES"),
    ("seawater._signed(x, x)", "seawater._signed is not in seawater.KERNEL_NAMES"),
    ("seawater.T_SAFE(x)", "seawater.T_SAFE is not in seawater.KERNEL_NAMES"),
    ("seawater.TEMP_KELVIN[0]", "seawater.TEMP_KELVIN is not in seawater.KERNEL_CONSTANTS"),
    ("ops.fori_loop(0, 2, seawater.state, x)", "ops.fori_loop body seawater.state"),
    ("ops.select(x > 0.0, seawater.state, x)",
     "seawater.state is not in seawater.KERNEL_CONSTANTS"),
])
def test_seawater_names(expression, finding):
    """A kernel calls the names of ``seawater.KERNEL_NAMES`` and loads those of
    ``seawater.KERNEL_CONSTANTS``: two lists, each checked at its own place; anything else is one
    finding of rule 1 (of rule 4 for a loop body).

    Mutant: a call checked against the constants as well as the names -> ``seawater.T_SAFE(x)``
    gives no finding, red."""
    source = ("from kelp.api import ops, seawater\n\n\ndef k(x):\n"
              f"    return {expression}\n")
    findings = _check_snippet(source)
    if finding is None:
        assert findings == []
    else:
        assert len(findings) == 1 and finding in findings[0], findings
        rule = 4 if "fori_loop" in finding else 1
        assert findings[0].startswith(f"<snippet>:5 k: rule {rule}: "), findings


def test_kernel_functions_entries_checked(tmp_path):
    """``KERNEL_FUNCTIONS`` may hold only top-level functions of the module itself.

    Mutant: the entry check removed -> red."""
    path = tmp_path / "phys_entries.py"
    path.write_text("import math\nfrom kelp.api import ops\n\n\ndef k(x):\n    return x\n\n\n"
                    "KERNEL_FUNCTIONS = (k, math.sqrt, ops.sqrt)\n", encoding="utf-8")
    findings = check_module(_load_from(path, "phys_entries"))
    assert len(findings) == 2, findings
    assert all("rule 1: KERNEL_FUNCTIONS entry" in f for f in findings), findings


def test_integer_property_outputs_integral_and_in_range():
    """Every kernel of a configured module
    (``_configured_modules``) that writes an integer property returns, on every row of its
    ``RULE3_INPUTS`` table, an integral value inside the property's dtype for that output; kernels
    of each of the four hooks are checked.

    Mutants: a kernel returning a half-integer for such an output -> red (pinned on a fixture by
    ``test_ast_rules_integer_outputs``); a hook left out of ``integer_output_positions`` -> red."""
    hooks = set()
    for physics, module in _configured_modules():
        for spec in module.kernels():
            positions = integer_output_positions(spec, tuple(module.properties()))
            if positions:
                hooks.add(spec.hook)
                key = f"{physics.__name__}.{spec.function.__name__}"
                check_integer_outputs(spec.function, RULE3_INPUTS[key], positions)
    assert hooks == {"init_particles", "post_step", "update_state", "post_resolve"}


_INTEGER_KERNEL = """from kelp.api import ops


def post_count(status0, x):
    return status0, 0.0, x, ops.select(x > 0.0, 1.0, 0.0)


KERNEL_FUNCTIONS = (post_count,)
"""


@pytest.mark.parametrize("dtype,value,error", [
    ("int32", 2.0, None), ("int32", -7.0, None), ("int32", 2.5, "is not integral"),
    ("int32", 2.0 ** 31, "outside [-2147483648, 2147483647]"),
    ("int8", 127.0, None), ("int8", 128.0, "outside [-128, 127]"),
    ("uint8", 255.0, None), ("uint8", -1.0, "outside [0, 255]"),
], ids=["int32", "int32_negative", "half", "int32_high", "int8_top", "int8_high", "uint8_top",
        "uint8_negative"])
def test_ast_rules_integer_outputs(tmp_path, monkeypatch, dtype, value, error):
    """A fixture kernel that follows rules 1-5 and writes its input ``x`` to an integer property
    under a mask: the integer-output check fails on a row giving ``2.5`` for an ``int32`` output
    and on values outside the dtype (``2**31``, ``128`` for ``int8``, ``-1`` for ``uint8``),
    while the finite-branch check passes on every one of these rows (it sees only finite values).

    Mutant: ``check_integer_outputs`` checking finiteness only -> red on ``half`` and the range
    rows; the range check dropped -> red on the range rows."""
    from kelp.api import KernelSpec, PropertySpec
    path = tmp_path / "phys_integer.py"
    path.write_text(_INTEGER_KERNEL, encoding="utf-8")
    module = _load_from(path, "phys_integer")
    assert check_module(module) == []
    spec = KernelSpec("post_step", module.post_count, ("status0", "x"),
                      ("status", "reason", "p_count", "mask.set"),
                      write_when=(("p_count", "mask.set"),))
    props = (PropertySpec("p_count", dtype, initial=0, scope="trajectory"),)
    positions = integer_output_positions(spec, props)
    assert positions == {2: dtype}
    rows = [(1, value)]
    check_select_branches(module.post_count, rows, monkeypatch)
    if error is None:
        check_integer_outputs(module.post_count, rows, positions)
    else:
        with pytest.raises(AssertionError, match=re.escape(error)):
            check_integer_outputs(module.post_count, rows, positions)
