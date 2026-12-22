"""Compiled drivers that call module kernels, generated as Python source.

The core owns the loop over the particles; a module owns its kernel, a plain
Python function written with :mod:`kelp.api.ops`.  This module writes the
loop that calls a set of kernels as Python source into a folder of generated
files, imports it and lets Numba compile it with ``cache=True``:

- :func:`bind_kernel` checks that a kernel can be named from generated
  source (a plain top-level function of an importable module, positional
  parameters only) and attaches its module id;
- :func:`render_sum_driver` renders the summed-scalar driver: for each active
  particle the sum of one float output per kernel, in the given order
  (``acc = k0``, then ``acc = acc + kj``); :func:`render_call` renders one
  kernel's call;
- :func:`kernel_closure` lists the modules whose code the compiled driver
  contains: the kernels' modules and, recursively, the modules of their own
  top-level package they import (``kelp.api`` and every other package stop
  the walk; :data:`FIXED_DEPENDENCIES` covers the compiled operations);
- :func:`fingerprint` hashes the rendered source, the Numba version and the
  bytes of every source file in the closure and in
  :data:`FIXED_DEPENDENCIES`; the generated file is named by it, so an edited
  physics source gives a new file and a new compiled driver instead of a
  stale cached one (Numba checks only the stamp of the caller's own file);
- :func:`build` creates the file atomically if it is absent (the first
  process to link it wins; an existing file is never rewritten or touched,
  since Numba's cache index stores its modification time and size), touches a
  separate last-use stamp and imports it;
- :func:`clean_generated` removes drivers not used for
  :data:`CLEANUP_AGE_DAYS` days; nothing is ever removed automatically.

The folder is :func:`generated_dir`: ``$KELP_GENERATED_DIR``, else
``$NUMBA_CACHE_DIR/kelp_generated``, else ``kelp/generated`` under
``$XDG_CACHE_HOME`` (by default the ``.cache`` folder of the home folder).  With ``NUMBA_CACHE_DIR`` set,
Numba keeps the compiled cache of a removed driver there (an orphan, which
may be wiped as any Numba cache).

Known limit: the fingerprint reads the source files on disk, so a physics
source edited between the import of its module and the build of the driver
would be cached under the hash of the new text: edit physics only when no
run is starting.
"""
from __future__ import annotations

import _imp  # the interpreter's policy for hash-based bytecode files
import ast
import hashlib
import importlib.util
import inspect
import keyword
import marshal
import os
import re
import sys
import tempfile
import time
import types
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numba
import numpy as np

from kelp.api import MODULE_ID_MIN, KernelSpec
from kelp.backends.numba import ops_numba  # noqa: F401  (registers the compiled operations)

__all__ = [
    "CLEANUP_AGE_DAYS", "DERIVED_INPUTS", "FILE_PREFIX", "FIXED_DEPENDENCIES", "PER_CALL_SCALARS",
    "PER_KERNEL_INPUTS", "BoundKernel", "Generated", "SumDriver", "SumLayout", "bind_kernel",
    "build", "clean_generated", "fingerprint", "generated_dir", "hashed_modules", "kernel_closure",
    "render_call", "render_sum_driver",
]

#: The name prefix of every generated file
FILE_PREFIX = "kelp_gen_drv_"
#: :func:`clean_generated` removes drivers whose last use is older than this
CLEANUP_AGE_DAYS = 30
#: The modules whose code a compiled driver contains besides the kernels' closure
FIXED_DEPENDENCIES: Tuple[str, ...] = ("kelp.api.ops", "kelp.backends.numba.driver_gen",
                                       "kelp.backends.numba.ops_numba", "kelp.numerics.diffusion")
#: Scalars passed once per call, with their types, in argument order
PER_CALL_SCALARS: Mapping[str, type] = types.MappingProxyType({
    "t": np.float64, "dt": np.float64, "time_dir": np.float64, "g": np.uint64,
    "real_id": np.uint64, "dt_sub": np.float64, "sub_step": np.uint64,
})
#: Inputs that take one value per kernel: its seed (passed at call time) and its module id
PER_KERNEL_INPUTS = ("seed", "module_id")
#: Inputs the driver forms itself: ``pid = pid_offset + i``
DERIVED_INPUTS = ("pid",)

_UINT64_SCALARS = tuple(n for n, t in PER_CALL_SCALARS.items() if t is np.uint64)
_STOP_PACKAGE = "kelp.api"
_TMP_AGE_SECONDS = 86400.0
_DRIVER_RE = re.compile(re.escape(FILE_PREFIX) + r"([0-9a-f]{32})\.py\Z")
_SOURCE_RULE = ("the generated driver hashes the source of every kernel module and the modules "
                "it imports from its own package; valid: a module installed with its .py files")


# ---------------------------------------------------------------------------
# Binding a kernel
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BoundKernel:
    """A kernel checked by :func:`bind_kernel`, with the module id its draws use."""
    spec: KernelSpec
    module_id: int


def _kernel_name(fn) -> str:
    module = getattr(fn, "__module__", None)
    qualname = getattr(fn, "__qualname__", None) or getattr(fn, "__name__", None) or repr(fn)
    return f"{module}.{qualname}"


def _parses_as_name(text: str) -> bool:
    """``text`` is an identifier, not a keyword, and unchanged by the NFKC
    normalization the parser applies to identifiers."""
    return (text.isidentifier() and not keyword.iskeyword(text)
            and unicodedata.normalize("NFKC", text) == text)


def bind_kernel(spec: KernelSpec, module_id: int) -> BoundKernel:
    """Check that ``spec.function`` can be called from a generated driver.

    Parameters
    ----------
    spec : KernelSpec
        The kernel; ``spec.hook`` is not read (the driver chooses the hook).
    module_id : int
        The module's id, in ``[MODULE_ID_MIN, 2**16)``.

    Returns
    -------
    BoundKernel

    Raises
    ------
    ValueError
        Naming the kernel and the rule: the function is not a plain Python
        function, is a lambda, a nested function or a method, lives in
        ``__main__``, is not its module's attribute of its name, has defaults,
        ``*args``, ``**kwargs`` or keyword-only parameters, or has a number of
        parameters other than ``len(spec.inputs)``; the module id is not an
        integer (a ``bool`` is refused) or outside its range.
    """
    fn = spec.function
    name = _kernel_name(fn)

    def refuse(rule: str):
        return ValueError(f"kelp: kernel {name}: {rule}")

    if not isinstance(fn, types.FunctionType):
        raise refuse(f"a kernel must be a plain Python function, got a {type(fn).__name__} "
                     "(not a Numba dispatcher, a builtin or a functools.partial)")
    if fn.__name__ == "<lambda>":
        raise refuse("a kernel must be a top-level def of its module, not a lambda")
    if fn.__qualname__ != fn.__name__:
        raise refuse("a kernel must be a top-level function of its module, not a nested "
                     f"function or a method (qualified name {fn.__qualname__!r})")
    if fn.__module__ == "__main__":
        raise refuse("a kernel must live in an importable module, not in __main__")
    if not (isinstance(fn.__module__, str)
            and all(_parses_as_name(part) for part in fn.__module__.split("."))):
        raise refuse(f"the module name {fn.__module__!r} is not a dotted Python name "
                     "(the generated driver imports it by name)")
    if not _parses_as_name(fn.__name__):
        raise refuse(f"the function name {fn.__name__!r} is not a Python name "
                     "(the generated driver calls it by name)")
    module = sys.modules.get(fn.__module__)
    if module is None or getattr(module, fn.__name__, None) is not fn:
        raise refuse(f"a kernel must be the attribute {fn.__name__!r} of its module "
                     f"{fn.__module__!r} (the generated driver imports it by name)")
    params = list(inspect.signature(fn).parameters.values())
    for p in params:
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            raise refuse(f"*{p.name} is not allowed: positional parameters only")
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            raise refuse(f"**{p.name} is not allowed: positional parameters only")
        if p.kind is inspect.Parameter.KEYWORD_ONLY:
            raise refuse(f"the keyword-only parameter {p.name!r} is not allowed: "
                         "positional parameters only")
        if p.default is not inspect.Parameter.empty:
            raise refuse(f"the parameter {p.name!r} has a default value: no defaults allowed")
    if len(spec.inputs) != len(params):
        raise refuse(f"{len(spec.inputs)} inputs {tuple(spec.inputs)} for {len(params)} "
                     "parameters: one input per parameter")
    if isinstance(module_id, (bool, np.bool_)) or not isinstance(module_id, (int, np.integer)):
        raise refuse(f"module_id must be an integer, got {module_id!r}")
    if not MODULE_ID_MIN <= int(module_id) < 2 ** 16:
        raise refuse(f"module_id {int(module_id)} is outside [{MODULE_ID_MIN}, {2 ** 16})")
    return BoundKernel(spec=spec, module_id=int(module_id))


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SumLayout:
    """The per-particle float64 arrays of a summed-scalar driver, in argument order."""
    particle: Tuple[str, ...]


def render_call(kernel: BoundKernel, k: int, args: Mapping[str, str]) -> str:
    """The call expression ``_k<k>(...)`` of one kernel.

    ``args`` maps each input name to its expression in the driver; the
    arguments follow ``kernel.spec.inputs``.  A name missing from ``args`` is
    refused (``ValueError`` listing the valid names).
    """
    parts = []
    for name in kernel.spec.inputs:
        if name not in args:
            raise ValueError(f"kelp: kernel {_kernel_name(kernel.spec.function)}: unknown input "
                             f"{name!r}; valid: {', '.join(args)}")
        parts.append(args[name])
    return f"_k{int(k)}({', '.join(parts)})"


def _check_kernels(kernels) -> Tuple[BoundKernel, ...]:
    kernels = tuple(kernels)
    if not kernels:
        raise ValueError("kelp: no module kernel: a driver needs at least one kernel "
                         "(no kernel means no driver)")
    for kernel in kernels:
        if not isinstance(kernel, BoundKernel):
            raise ValueError(f"kelp: {kernel!r} is not a BoundKernel: bind each kernel "
                             "with bind_kernel first")
    return kernels


def _check_layout(layout: SumLayout) -> Tuple[str, ...]:
    if not isinstance(layout, SumLayout):
        raise ValueError(f"kelp: {layout!r} is not a SumLayout")
    names = tuple(layout.particle)
    reserved = set(PER_CALL_SCALARS) | set(PER_KERNEL_INPUTS) | set(DERIVED_INPUTS)
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f"kelp: the particle array name {name!r} is not a str")
        if name in reserved:
            raise ValueError(f"kelp: the particle array name {name!r} is a per-call, per-kernel "
                             f"or derived input name; reserved: {', '.join(sorted(reserved))}")
    if len(set(names)) != len(names):
        raise ValueError(f"kelp: the particle array names {names} are not unique")
    return names


def _scalars_read(kernels: Sequence[BoundKernel]) -> Tuple[str, ...]:
    read = {n for kernel in kernels for n in kernel.spec.inputs}
    return tuple(n for n in PER_CALL_SCALARS if n in read)


def _reads_seed(kernels: Sequence[BoundKernel]) -> bool:
    return any("seed" in kernel.spec.inputs for kernel in kernels)


def _render(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
            closure: Sequence[str]) -> str:
    for kernel in kernels:
        if len(kernel.spec.outputs) != 1:
            raise ValueError(f"kelp: kernel {_kernel_name(kernel.spec.function)}: a summed kernel "
                             f"has exactly one output, got {tuple(kernel.spec.outputs)}")

    aliases: Dict[str, str] = {}
    for kernel in kernels:
        mod = kernel.spec.function.__module__
        if mod not in aliases:
            aliases[mod] = f"_m{len(aliases)}"
    scalars = _scalars_read(kernels)
    closure_text = "(" + ", ".join(f'"{n}"' for n in closure) + ("," if len(closure) == 1 else "") + ")"

    lines = [
        "# Generated by kelp.backends.numba.driver_gen; do not edit.",
        "import numpy as np",
        "from numba import njit, prange",
        "from kelp.backends.numba import ops_numba as _ops_numba",
    ]
    lines += [f"import {mod} as {alias}" for mod, alias in aliases.items()]
    lines.append(f"_ops_numba.register_physics_modules({closure_text})")
    for k, kernel in enumerate(kernels):
        fn = kernel.spec.function
        lines.append(f"_k{k} = {aliases[fn.__module__]}.{fn.__name__}")
    signature = (["active", "pid_offset", "kernel_seed"] + [f"s_{n}" for n in scalars]
                 + [f"p_{j}" for j in range(len(particle))] + ["out"])
    lines += [
        "",
        "@njit(parallel=True, cache=True)",
        f"def drive({', '.join(signature)}):",
        "    for i in prange(out.shape[0]):",
        "        if active[i]:",
        "            pid = np.uint64(pid_offset) + np.uint64(i)",
    ]
    for k, kernel in enumerate(kernels):
        # the input vocabulary: render_call refuses any other name, listing these
        args = {name: f"p_{j}[i]" for j, name in enumerate(particle)}
        args.update({name: f"s_{name}" for name in PER_CALL_SCALARS})
        args["seed"] = f"kernel_seed[{k}]"
        args["module_id"] = f"np.uint64({kernel.module_id})"
        args["pid"] = "pid"
        call = render_call(kernel, k, args)
        lines.append(f"            acc = {call}" if k == 0 else f"            acc = acc + {call}")
    lines += [
        "            out[i] = acc",
        "        else:",
        "            out[i] = 0.0",
        "    return out",
        "",
    ]
    return "\n".join(lines)


def render_sum_driver(kernels: Sequence[BoundKernel], layout: SumLayout) -> str:
    """The Python source of the summed-scalar driver.

    ``drive(active, pid_offset, kernel_seed, <per-call scalars read>,
    <particle arrays>, out)`` writes, for each particle ``i`` with
    ``active[i]``, the sum of the kernels' outputs in the given order
    (``acc = k0``, then ``acc = acc + kj``) to ``out[i]``, and ``0.0`` for an
    inactive particle.  Inputs: the names of ``layout.particle`` (``p_j[i]``),
    the names of :data:`PER_CALL_SCALARS` (``s_<name>``), ``seed``
    (``kernel_seed[k]``, passed at call time), ``module_id`` (the bound id as
    a ``np.uint64`` literal) and ``pid`` (``pid_offset + i``).  The text is
    deterministic.

    Raises
    ------
    ValueError
        No kernel; an unknown input name (the message lists the valid
        ones); a kernel without exactly one output; a layout name that is a
        per-call, per-kernel or derived input name; a kernel module without
        a Python source file (see :func:`kernel_closure`).
    """
    kernels = _check_kernels(kernels)
    particle = _check_layout(layout)
    closure = kernel_closure([kernel.spec.function for kernel in kernels])
    return _render(kernels, particle, closure)


# ---------------------------------------------------------------------------
# The import closure and the fingerprint
# ---------------------------------------------------------------------------


def _spec_of(name: str):
    """The import spec of ``name``: the loaded module's, else ``find_spec``
    (which imports the parent package, not the module); ``None`` if absent."""
    module = sys.modules.get(name)
    if module is not None:
        return getattr(module, "__spec__", None)
    try:
        return importlib.util.find_spec(name)
    except (ImportError, ValueError):
        return None


def _source_path(name: str) -> Path:
    """The ``.py`` file of module ``name``; refused (``ValueError``) if it has none."""
    spec = _spec_of(name)
    origin = getattr(spec, "origin", None) if spec is not None else None
    if not (isinstance(origin, str) and origin.endswith(".py") and os.path.isfile(origin)):
        raise ValueError(f"kelp: the kernel module {name} has no Python source file ({origin}); "
                         + _SOURCE_RULE)
    return Path(origin)


def _source_bytes(name: str) -> bytes:
    """The bytes of the ``.py`` file of module ``name``."""
    return _source_path(name).read_bytes()


def _followed(target: str, top: str) -> bool:
    return (target.split(".")[0] == top
            and not (target == _STOP_PACKAGE or target.startswith(_STOP_PACKAGE + ".")))


def _is_package(name: str) -> bool:
    spec = _spec_of(name)
    return spec is not None and spec.submodule_search_locations is not None


def _imports_of(name: str) -> List[str]:
    """The modules ``name`` imports (every scope) that the closure follows."""
    path = _source_path(name)
    spec = _spec_of(name)
    package = (spec.parent if spec is not None else None) or ""
    top = name.split(".")[0]
    tree = ast.parse(path.read_bytes(), filename=str(path))
    found: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [alias.name for alias in node.names if _followed(alias.name, top)]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                try:
                    base = importlib.util.resolve_name("." * node.level + (node.module or ""),
                                                       package)
                except (ImportError, ValueError):
                    continue
            else:
                base = node.module or ""
            if not base or not _followed(base, top):
                continue
            if not _is_package(base):
                found.append(base)
                continue
            for alias in node.names:
                sub = f"{base}.{alias.name}"
                target = sub if alias.name != "*" and _spec_of(sub) is not None else base
                if _followed(target, top):
                    found.append(target)
    return found


def kernel_closure(functions: Sequence[Callable]) -> Tuple[str, ...]:
    """The modules whose code a driver of ``functions`` contains, sorted.

    Starts from the modules of the functions; for each module, every
    ``import`` and ``from ... import`` at every scope of its source is
    followed when the target has the module's top-level package and is not
    ``kelp.api`` or below (``from P import n`` is ``P.n`` when ``P`` is a
    package with a submodule ``n``, else ``P``); everything else stops the
    walk.  A plain top-level module therefore follows nothing.

    Raises
    ------
    ValueError
        A visited module has no ``.py`` source file.
    """
    queue = [fn.__module__ for fn in functions]
    visited = set()
    while queue:
        name = queue.pop()
        if name in visited:
            continue
        visited.add(name)
        queue += [t for t in _imports_of(name) if t not in visited]
    return tuple(sorted(visited))


def _is_namespace_package(name: str) -> bool:
    spec = _spec_of(name)
    return (spec is not None and spec.submodule_search_locations is not None
            and getattr(spec, "origin", None) in (None, "namespace"))


def hashed_modules(closure: Sequence[str]) -> Tuple[str, ...]:
    """The modules whose source the fingerprint hashes besides
    :data:`FIXED_DEPENDENCIES`, sorted: ``closure``, every package above one
    of the set (its ``__init__.py`` runs first and may set what a kernel
    reads; a namespace package has none and is left out) and what such a
    package imports, by the rules of :func:`kernel_closure`, to a fixed point.
    """
    queue = list(closure)
    seen = set()
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        parts = name.split(".")
        queue += [parent for parent in (".".join(parts[:i]) for i in range(1, len(parts)))
                  if parent not in seen and not _is_namespace_package(parent)]
        queue += [t for t in _imports_of(name) if t not in seen]
    return tuple(sorted(seen))


def fingerprint(source: str, closure: Sequence[str]) -> str:
    """The first 32 hex digits of a SHA-256 over the Numba version, the
    rendered ``source`` and the source bytes of every module of
    :func:`hashed_modules` of ``closure`` and of :data:`FIXED_DEPENDENCIES`,
    as length-prefixed records."""
    h = hashlib.sha256()

    def put(tag: bytes, data: bytes) -> None:
        h.update(tag + b"\0" + len(data).to_bytes(8, "big") + data)

    put(b"numba", numba.__version__.encode())
    put(b"source", source.encode("utf-8"))
    for name in sorted(set(hashed_modules(closure)) | set(FIXED_DEPENDENCIES)):
        put(b"module:" + name.encode(), _source_bytes(name))
    return h.hexdigest()[:32]


def _names_used(fn: types.FunctionType) -> set:
    """The global and attribute names the code of ``fn`` (nested code included) loads."""
    names = set()
    codes = [fn.__code__]
    while codes:
        code = codes.pop()
        names.update(code.co_names)
        codes += [c for c in code.co_consts if isinstance(c, types.CodeType)]
    return names


def _refuse_cached_helpers(functions: Sequence[Callable], closure: Sequence[str]) -> None:
    """Refuse a Numba dispatcher with a disk cache of its own (``cache=True``)
    that a kernel may call: one defined in a module of ``closure`` and reached
    from ``functions`` by name, through the plain functions of the closure
    they name (a module attribute counts when the code names both).  Its
    cache is keyed by its own file alone, so an edit of a module it reads
    would not reach it, while the driver's fingerprint changes.  A dispatcher
    the kernels never name (Python-side setup) is not refused."""
    from numba.core.caching import NullCache
    from numba.core.dispatcher import Dispatcher

    modules = set(closure)
    stack = list(functions)
    seen = set()
    while stack:
        fn = stack.pop()
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        names = _names_used(fn)
        targets = [fn.__globals__[n] for n in names if n in fn.__globals__]
        for obj in list(targets):
            if isinstance(obj, types.ModuleType) and obj.__name__ in modules:
                attrs = vars(obj)
                targets += [attrs[n] for n in names if n in attrs]
        for obj in targets:
            if isinstance(obj, Dispatcher):
                home = getattr(getattr(obj, "py_func", None), "__module__", None)
                if home in modules and not isinstance(getattr(obj, "_cache", None), NullCache):
                    raise ValueError(
                        f"kelp: the kernel module {home} defines the compiled function "
                        f"{obj.py_func.__name__!r} with a disk cache of its own (a Numba "
                        "dispatcher with cache=True) that a kernel calls; its cache does not "
                        "follow the sources the driver hashes: write it as a plain function (the "
                        "driver compiles it under its fingerprint)")
                if home in modules:
                    stack.append(obj.py_func)
            elif isinstance(obj, types.FunctionType) and obj.__module__ in modules:
                stack.append(obj)


def _loaded_code_is_stale(module: types.ModuleType) -> Optional[str]:
    """The bytecode file of ``module``, if Python accepts it for the current
    source by its own rule (a timestamp file: the whole-second mtime and the
    size; a hash-based file: the hash when the interpreter's policy checks
    it, else unchecked) although it does not match that source; else ``None``."""
    spec = getattr(module, "__spec__", None)
    origin = getattr(spec, "origin", None)
    cached = getattr(spec, "cached", None)
    if not (isinstance(origin, str) and origin.endswith(".py") and isinstance(cached, str)):
        return None
    try:
        data = Path(cached).read_bytes()
        stat = os.stat(origin)
    except OSError:
        return None
    if len(data) < 16 or data[:4] != importlib.util.MAGIC_NUMBER:
        return None
    flags = int.from_bytes(data[4:8], "little")
    source = Path(origin).read_bytes()
    if flags & 0b1:  # hash-based: Python checks the hash unless its policy says not to
        policy = getattr(_imp, "check_hash_based_pycs", "default")
        if policy != "never" and (flags & 0b10 or policy == "always"):
            accepted = data[8:16] == importlib.util.source_hash(source)
        else:
            accepted = True
    else:
        accepted = (int.from_bytes(data[8:12], "little") == (int(stat.st_mtime) & 0xFFFFFFFF)
                    and int.from_bytes(data[12:16], "little") == (stat.st_size & 0xFFFFFFFF))
    if not accepted:
        return None
    try:
        loaded = marshal.loads(data[16:])
    except (EOFError, ValueError, TypeError):
        return None
    if loaded == compile(source, origin, "exec", dont_inherit=True):
        return None
    return cached


def _refuse_stale_bytecode(names: Sequence[str]) -> None:
    """Refuse a loaded module of ``names`` whose code came from a bytecode file
    that does not match its source: the fingerprint hashes the source, the
    compiled driver would hold the stale code under it."""
    for name in names:
        module = sys.modules.get(name)
        stale = _loaded_code_is_stale(module) if module is not None else None
        if stale is not None:
            raise ValueError(
                f"kelp: the kernel module {name} was loaded from the bytecode file {stale}, "
                "which does not match its source (the source was rewritten at the same size "
                "within the same second); remove that file and start again")


# ---------------------------------------------------------------------------
# The folder, the atomic create, the import
# ---------------------------------------------------------------------------


def _folder_error(folder, error: BaseException) -> RuntimeError:
    return RuntimeError(f"kelp: cannot write the generated driver into {folder} ({error}); "
                        "set KELP_GENERATED_DIR to a writable folder")


def generated_dir() -> Path:
    """The folder of the generated drivers, created if absent.

    ``$KELP_GENERATED_DIR``; else ``$NUMBA_CACHE_DIR/kelp_generated``; else
    ``kelp/generated`` under ``$XDG_CACHE_HOME`` (by default the ``.cache``
    folder of the home folder).  An empty variable counts as unset; each path
    is expanded (a leading ``~`` is the home folder) and made absolute.
    """
    kelp_dir = os.environ.get("KELP_GENERATED_DIR", "")
    numba_dir = os.environ.get("NUMBA_CACHE_DIR", "")
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    if kelp_dir:
        folder = Path(kelp_dir).expanduser().resolve()
    elif numba_dir:
        folder = Path(numba_dir).expanduser().resolve() / "kelp_generated"
    else:
        base = Path(xdg) if xdg else Path("~") / ".cache"
        folder = base.expanduser().resolve() / "kelp" / "generated"
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise _folder_error(folder, error) from error
    return folder


@dataclass(frozen=True)
class Generated:
    """A generated driver file and the module imported from it."""
    path: Path
    module: types.ModuleType
    fingerprint: str
    created: bool


def _create(folder: Path, path: Path, fp: str, source: str) -> bool:
    """Create ``path`` with ``source`` unless it exists; True if this call created it."""
    if path.exists():
        return False
    try:
        fd, tmp = tempfile.mkstemp(prefix=f"{FILE_PREFIX}{fp}.", suffix=".tmp", dir=folder)
    except OSError as error:
        raise _folder_error(folder, error) from error
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(source)
        os.chmod(tmp, 0o644)
        try:
            os.link(tmp, path)        # the first process wins; an existing file is never replaced
        except FileExistsError:
            return False              # another process won; its file is identical
        return True
    except OSError as error:
        raise _folder_error(folder, error) from error
    finally:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass


def _touch_stamp(folder: Path, stamp: Path, created: bool) -> None:
    """Move the last-use stamp to now (never the driver file itself)."""
    try:
        try:
            os.utime(stamp)
        except FileNotFoundError:
            os.close(os.open(stamp, os.O_WRONLY | os.O_CREAT, 0o644))
    except PermissionError as error:
        if created:
            raise _folder_error(folder, error) from error
        # a folder warmed by another user: the driver exists, its stamp is not ours
    except OSError as error:
        raise _folder_error(folder, error) from error


def _exec_module(loader, module: types.ModuleType) -> None:
    loader.exec_module(module)


def _load(path: Path, name: str) -> types.ModuleType:
    module = sys.modules.get(name)
    if module is not None:
        loaded = getattr(module, "__file__", None)
        if loaded and Path(loaded).resolve() == path.resolve():
            return module
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    try:
        _exec_module(spec.loader, module)
    except BaseException:
        if sys.modules.get(name) is module:
            del sys.modules[name]
        raise
    sys.modules[name] = module
    return module


def build(source: str, closure: Sequence[str], *, folder: Optional[Path] = None) -> Generated:
    """Write ``source`` as ``<folder>/kelp_gen_drv_<fingerprint>.py`` if absent and import it.

    The file is created atomically (a temporary file hard-linked to its
    name: of two processes, exactly one creates it, both import the same
    bytes) and never rewritten or touched afterwards; the last use is the
    stamp ``kelp_gen_drv_<fingerprint>.used``.  A module of that name already
    imported from the same file is reused.  If the file disappears between
    its creation and its import (a concurrent :func:`clean_generated`), the
    sequence is repeated once.  ``build`` never removes a file.

    Raises
    ------
    RuntimeError
        The folder cannot be created or written.
    ValueError
        A hashed module has no ``.py`` source file, or was loaded from
        bytecode that does not match its source; nothing is written then.
    """
    _refuse_stale_bytecode(sorted(set(hashed_modules(closure)) | set(FIXED_DEPENDENCIES)))
    fp = fingerprint(source, closure)
    if folder is None:
        folder = generated_dir()
    else:
        folder = Path(folder).expanduser().resolve()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise _folder_error(folder, error) from error
    name = f"{FILE_PREFIX}{fp}"
    path = folder / f"{name}.py"
    stamp = folder / f"{name}.used"
    created = False
    for attempt in range(2):
        new = _create(folder, path, fp, source)
        created = created or new
        _touch_stamp(folder, stamp, new)
        try:
            module = _load(path, name)
        except FileNotFoundError:
            if attempt:
                raise
            continue
        return Generated(path=path, module=module, fingerprint=fp, created=created)
    raise AssertionError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------------------
# Cleanup (explicit only)
# ---------------------------------------------------------------------------


def _mtime(path: Path) -> Optional[float]:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return None


def _remove(path: Path, removed: List[Path]) -> None:
    try:
        os.unlink(path)
    except (FileNotFoundError, PermissionError):
        return
    removed.append(path)


def clean_generated(folder: Optional[Path] = None, *, older_than_days: float = CLEANUP_AGE_DAYS,
                    keep: Union[str, Sequence[str]] = (),
                    now: Optional[float] = None) -> Tuple[Path, ...]:
    """Remove the generated drivers not used for ``older_than_days`` days.

    Called only explicitly (by a user or a test); no build removes a file.
    In ``folder`` (default :func:`generated_dir`) only:

    - every ``kelp_gen_drv_<32 hex digits>.py`` whose fingerprint is not in
      ``keep`` and whose last use (the newer modification time of the
      ``.py`` and of its ``.used`` stamp) is older than ``older_than_days``,
      with its stamp and its ``__pycache__/kelp_gen_drv_<fingerprint>.*``
      files (Python's bytecode and Numba's in-tree cache);
    - every ``kelp_gen_drv_*.tmp`` older than one day (left by a crash
      between writing and linking).

    Nothing else is removed: no other name, no subfolder, no file under
    ``NUMBA_CACHE_DIR``.  A file that another process removed first or that
    belongs to another user is skipped.

    Returns
    -------
    tuple of Path
        The removed files.
    """
    folder = generated_dir() if folder is None else Path(folder).expanduser().resolve()
    keep_set = {keep} if isinstance(keep, str) else set(keep)
    now = time.time() if now is None else float(now)
    limit = float(older_than_days) * 86400.0
    removed: List[Path] = []
    try:
        entries = sorted(os.scandir(folder), key=lambda e: e.name)
    except FileNotFoundError:
        return ()
    for entry in entries:
        if not entry.is_file(follow_symlinks=False):
            continue
        match = _DRIVER_RE.match(entry.name)
        if match:
            fp = match.group(1)
            if fp in keep_set:
                continue
            path = folder / entry.name
            stamp = folder / f"{FILE_PREFIX}{fp}.used"
            times = [t for t in (_mtime(path), _mtime(stamp)) if t is not None]
            if not times or now - max(times) <= limit:
                continue
            _remove(path, removed)
            _remove(stamp, removed)
            pycache = folder / "__pycache__"
            if pycache.is_dir():
                for cached in sorted(pycache.glob(f"{FILE_PREFIX}{fp}.*")):
                    _remove(cached, removed)
        elif entry.name.startswith(FILE_PREFIX) and entry.name.endswith(".tmp"):
            path = folder / entry.name
            mtime = _mtime(path)
            if mtime is not None and now - mtime > _TMP_AGE_SECONDS:
                _remove(path, removed)
    return tuple(removed)


# ---------------------------------------------------------------------------
# The summed-scalar driver
# ---------------------------------------------------------------------------


def _as_uint64(argument: str, value) -> np.uint64:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"kelp: {argument} must be an integer in [0, 2**64), got {value!r}")
    if not 0 <= int(value) < 2 ** 64:
        raise ValueError(f"kelp: {argument} must be an integer in [0, 2**64), got {int(value)}")
    return np.uint64(int(value))


def _as_float64(argument: str, value) -> np.float64:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)):
        raise ValueError(f"kelp: {argument} must be a real number, got {value!r}")
    return np.float64(value)


def _check_array(argument: str, array, dtype, n: Optional[int]) -> np.ndarray:
    if not isinstance(array, np.ndarray) or array.dtype != dtype or array.ndim != 1:
        got = (f"{array.dtype} array of {array.ndim} dimensions" if isinstance(array, np.ndarray)
               else type(array).__name__)
        raise ValueError(f"kelp: {argument} must be a 1-D {np.dtype(dtype)} array, got a {got}")
    if not array.flags.c_contiguous:
        raise ValueError(f"kelp: {argument} must be C-contiguous (pass a copy of the view)")
    if n is not None and array.shape[0] != n:
        raise ValueError(f"kelp: {argument} has length {array.shape[0]}, "
                         f"the particle count (len(out)) is {n}")
    return array


class SumDriver:
    """The generated summed-scalar driver of a list of bound kernels.

    Construction renders the source (:func:`render_sum_driver`), computes
    the closure and builds the file (:func:`build`); the compiled code is
    made at the first call (or loaded from Numba's cache).

    Attributes
    ----------
    source : str
    closure : tuple of str
    fingerprint : str
    path : Path
    created : bool
        Whether this process created the file.
    drive : the compiled function (a Numba dispatcher; the Python function
        with ``NUMBA_DISABLE_JIT=1``).
    """

    def __init__(self, kernels: Sequence[BoundKernel], layout: SumLayout) -> None:
        self.kernels = _check_kernels(kernels)
        self.layout = layout
        self._particle = _check_layout(layout)
        functions = [kernel.spec.function for kernel in self.kernels]
        self.closure = kernel_closure(functions)
        _refuse_cached_helpers(functions, self.closure)
        self.source = _render(self.kernels, self._particle, self.closure)
        generated = build(self.source, self.closure)
        self.fingerprint = generated.fingerprint
        self.path = generated.path
        self.created = generated.created
        self.module = generated.module
        self.drive = generated.module.drive
        self._scalars = _scalars_read(self.kernels)
        self._reads_seed = _reads_seed(self.kernels)

    def __call__(self, active: np.ndarray, particle: Mapping[str, np.ndarray], out: np.ndarray, *,
                 pid_offset: int = 0, scalars: Optional[Mapping[str, Union[int, float]]] = None,
                 seeds: Optional[Sequence[int]] = None) -> np.ndarray:
        """Fill ``out`` (float64, length ``P``) with the summed kernel outputs.

        Parameters
        ----------
        active : bool array of length ``P``
        particle : mapping of every name of ``layout.particle`` to a float64
            array of length ``P`` (C-contiguous)
        out : float64 array; its length is ``P``
        pid_offset : int
            The id of particle 0 (``pid = pid_offset + i``), in ``[0, 2**64)``.
        scalars : mapping
            A value for every name of :data:`PER_CALL_SCALARS` a kernel reads.
        seeds : sequence of int
            One seed per kernel, in ``[0, 2**64)``; may be omitted when no
            kernel reads ``seed``.

        Raises
        ------
        ValueError
            Naming the argument: a wrong dtype, length or memory order, a
            missing or unknown name, ``seeds`` of the wrong length or missing,
            a value that is not an integer in ``[0, 2**64)`` (``bool``
            refused) where one is needed.
        """
        out = _check_array("out", out, np.float64, None)
        n = out.shape[0]
        active = _check_array("active", active, np.bool_, n)
        particle = {} if particle is None else particle
        for name in particle:
            if name not in self._particle:
                raise ValueError(f"kelp: particle: unknown array {name!r}; "
                                 f"valid: {', '.join(self._particle)}")
        arrays = []
        for name in self._particle:
            if name not in particle:
                raise ValueError(f"kelp: particle: the array {name!r} is missing")
            arrays.append(_check_array(f"particle[{name!r}]", particle[name], np.float64, n))
        scalars = {} if scalars is None else scalars
        for name in scalars:
            if name not in PER_CALL_SCALARS:
                raise ValueError(f"kelp: scalars: unknown name {name!r}; "
                                 f"valid: {', '.join(PER_CALL_SCALARS)}")
        values = []
        for name in self._scalars:
            if name not in scalars:
                raise ValueError(f"kelp: scalars: the value {name!r} is missing "
                                 f"(read by a kernel)")
            if PER_CALL_SCALARS[name] is np.uint64:
                values.append(_as_uint64(f"scalars[{name!r}]", scalars[name]))
            else:
                values.append(_as_float64(f"scalars[{name!r}]", scalars[name]))
        if seeds is None:
            if self._reads_seed:
                raise ValueError("kelp: seeds: missing; a kernel reads its seed, "
                                 f"give one per kernel ({len(self.kernels)})")
            kernel_seed = np.zeros(len(self.kernels), dtype=np.uint64)
        else:
            seeds = tuple(seeds)
            if len(seeds) != len(self.kernels):
                raise ValueError(f"kelp: seeds: {len(seeds)} given, one per kernel "
                                 f"({len(self.kernels)}) needed")
            kernel_seed = np.array([_as_uint64(f"seeds[{k}]", s) for k, s in enumerate(seeds)],
                                   dtype=np.uint64)
        offset = _as_uint64("pid_offset", pid_offset)
        self.drive(active, offset, kernel_seed, *values, *arrays, out)
        return out
