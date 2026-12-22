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
- :func:`kernel_closure` lists the modules whose functions the compiled
  driver calls: the modules of the plain functions the code of the kernels
  reaches (:mod:`kelp.api.ops`, NumPy, Numba, llvmlite and the standard
  library left out), read from memory;
- :func:`fingerprint` hashes the library versions, the rendered source and
  the code Numba compiles, read from memory
  (:mod:`kelp.backends.numba.fingerprint`): the code objects of every
  function reachable from the kernels, the global values they read and the
  fixed overloads and draws; the generated file is named by it, so changed
  physics gives a new file and a new compiled driver instead of a stale
  cached one (Numba checks only the stamp of the caller's own file);
- :func:`build` creates the file atomically if it is absent (the first
  process to link it wins; an existing file is never rewritten or touched,
  since Numba's cache index stores its modification time and size), touches a
  separate last-use stamp and imports it;
- :func:`clean_generated` removes drivers not used for
  :data:`CLEANUP_AGE_DAYS` days; nothing is ever removed automatically;
- :func:`before_compile` runs before a driver compiles: it refuses
  physics changed in memory since the build and drops Numba's in-process
  compiled physics (:func:`~kelp.backends.numba.ops_numba.forget_compiled_physics`),
  so a driver never links a callee compiled from older values.

The folder is :func:`generated_dir`, beside the run: ``$KELP_GENERATED_DIR``,
else ``kelp_generated`` in the run folder, else
``$NUMBA_CACHE_DIR/kelp_generated``, else a refusal; never the home folder,
never the KELP source tree (:func:`resolve_generated_dir` is the same order
without creating anything).  Numba keeps the compiled code of a driver under
``NUMBA_CACHE_DIR`` when it is set, else in the ``__pycache__`` folder beside
the driver.  With ``NUMBA_CACHE_DIR`` set, the compiled cache of a removed
driver stays there (an orphan, which may be wiped as any Numba cache).
"""
from __future__ import annotations

import importlib.util
import inspect
import keyword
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

import numpy as np

from kelp.api import MODULE_ID_MIN, KernelSpec
from kelp.backends.numba import ops_numba  # (importing it registers the compiled operations)
from kelp.backends.numba.fingerprint import (fingerprint, fingerprint_from_walk, walk,
                                             walk_for_driver)

__all__ = [
    "CLEANUP_AGE_DAYS", "DERIVED_INPUTS", "FILE_PREFIX", "PER_CALL_SCALARS",
    "PER_KERNEL_INPUTS", "RUN_FOLDER_NAME", "BoundKernel", "Generated", "SumDriver", "SumLayout",
    "before_compile", "bind_kernel", "build", "clean_generated", "fingerprint",
    "generated_dir", "kernel_closure", "render_call", "render_sum_driver",
    "resolve_generated_dir",
]

#: The name prefix of every generated file
FILE_PREFIX = "kelp_gen_drv_"
#: The folder of the generated drivers inside a run folder (and inside ``NUMBA_CACHE_DIR``)
RUN_FOLDER_NAME = "kelp_generated"
#: :func:`clean_generated` removes drivers whose last use is older than this
CLEANUP_AGE_DAYS = 30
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
_TMP_AGE_SECONDS = 86400.0
_DRIVER_RE = re.compile(re.escape(FILE_PREFIX) + r"([0-9a-f]{32})\.py\Z")
_FINGERPRINT_RE = re.compile(r"[0-9a-f]{32}\Z")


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


def _check_one_output(kernels: Sequence[BoundKernel], what: str) -> None:
    for kernel in kernels:
        if len(kernel.spec.outputs) != 1:
            raise ValueError(f"kelp: kernel {_kernel_name(kernel.spec.function)}: {what} "
                             f"has exactly one output, got {tuple(kernel.spec.outputs)}")


def _render_header(kernels: Sequence[BoundKernel], closure: Sequence[str],
                   generator: str = "kelp.backends.numba.driver_gen",
                   imports: Sequence[str] = ()) -> List[str]:
    """The lines before the driver function: the generated-file comment, the
    imports (NumPy, Numba, ``ops_numba``, then ``imports``, then each kernel
    module once as ``_m<j>``), the registration of the closure and one alias
    ``_k<k>`` per kernel, in the given order."""
    aliases: Dict[str, str] = {}
    for kernel in kernels:
        mod = kernel.spec.function.__module__
        if mod not in aliases:
            aliases[mod] = f"_m{len(aliases)}"
    closure_text = "(" + ", ".join(f'"{n}"' for n in closure) + ("," if len(closure) == 1 else "") + ")"
    lines = [
        f"# Generated by {generator}; do not edit.",
        "import numpy as np",
        "from numba import njit, prange",
        "from kelp.backends.numba import ops_numba as _ops_numba",
    ]
    lines += list(imports)
    lines += [f"import {mod} as {alias}" for mod, alias in aliases.items()]
    lines.append(f"_ops_numba.register_physics_modules({closure_text})")
    for k, kernel in enumerate(kernels):
        fn = kernel.spec.function
        lines.append(f"_k{k} = {aliases[fn.__module__]}.{fn.__name__}")
    return lines


def _render(kernels: Tuple[BoundKernel, ...], particle: Tuple[str, ...],
            closure: Sequence[str]) -> str:
    _check_one_output(kernels, "a summed kernel")
    scalars = _scalars_read(kernels)
    lines = _render_header(kernels, closure)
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
        per-call, per-kernel or derived input name; a value or a Numba
        registration the code walk refuses (see :func:`kernel_closure`).
    """
    kernels = _check_kernels(kernels)
    particle = _check_layout(layout)
    closure = kernel_closure([kernel.spec.function for kernel in kernels])
    return _render(kernels, particle, closure)


# ---------------------------------------------------------------------------
# The closure
# ---------------------------------------------------------------------------


def kernel_closure(functions: Sequence[Callable]) -> Tuple[str, ...]:
    """The modules whose plain functions a driver of ``functions`` calls, sorted.

    ``walk(functions).closure`` (:mod:`kelp.backends.numba.fingerprint`): the
    modules of the plain functions the code of ``functions`` reaches, read
    from memory (globals and the attributes of modules the code names;
    :mod:`kelp.api.ops`, NumPy, Numba, llvmlite and the standard library left
    out).  The generated driver registers them with
    :func:`kelp.backends.numba.ops_numba.register_physics_modules`.  No file
    is read: a module installed without ``.py`` files is accepted.

    Raises
    ------
    ValueError
        A value the walk cannot fingerprint, a function with a Numba
        registration of its own, or a Numba dispatcher outside ``kelp``.
    """
    return walk(functions).closure


# ---------------------------------------------------------------------------
# The folder, the atomic create, the import
# ---------------------------------------------------------------------------


def _folder_error(folder, error: BaseException) -> RuntimeError:
    return RuntimeError(f"kelp: cannot write the generated driver into {folder} ({error}); "
                        "set KELP_GENERATED_DIR to a writable folder")


def _absolute(path) -> Path:
    return Path(path).expanduser().resolve()


def resolve_generated_dir(run_folder: Optional[Path] = None) -> Optional[Path]:
    """The folder of the generated drivers, without creating it.

    In this order: ``$KELP_GENERATED_DIR``; else ``<run_folder>/kelp_generated``
    when a run folder is given; else ``$NUMBA_CACHE_DIR/kelp_generated``; else
    ``None``.  An empty variable counts as unset; each path is expanded (a
    leading tilde is the home folder) and made absolute.  Never the home
    folder or the KELP source tree by default.  Standard library only: no
    folder is created, no file is read, Numba is not called.

    Parameters
    ----------
    run_folder : path, optional
        The folder of the run's output (the parent of the trajectory store,
        else of the statistics store).
    """
    kelp_dir = os.environ.get("KELP_GENERATED_DIR", "")
    if kelp_dir:
        return _absolute(kelp_dir)
    if run_folder is not None:
        return _absolute(run_folder) / RUN_FOLDER_NAME
    numba_dir = os.environ.get("NUMBA_CACHE_DIR", "")
    if numba_dir:
        return _absolute(numba_dir) / RUN_FOLDER_NAME
    return None


def generated_dir(run_folder: Optional[Path] = None) -> Path:
    """The folder of the generated drivers, created if absent.

    The order of :func:`resolve_generated_dir`.

    Raises
    ------
    RuntimeError
        No folder: no run folder given and neither ``KELP_GENERATED_DIR``
        nor ``NUMBA_CACHE_DIR`` set; or the folder cannot be created.
    """
    folder = resolve_generated_dir(run_folder)
    if folder is None:
        raise RuntimeError("kelp: no folder for the generated drivers of the physics modules: "
                           "the run writes no output and neither KELP_GENERATED_DIR nor "
                           "NUMBA_CACHE_DIR is set; set KELP_GENERATED_DIR to a writable folder")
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


def build(source: str, fingerprint: str, *, folder: Optional[Path] = None) -> Generated:
    """Write ``source`` as ``<folder>/kelp_gen_drv_<fingerprint>.py`` if absent and import it.

    ``fingerprint`` is the name :func:`fingerprint` gives ``source`` and its
    kernels (32 hex digits).  ``folder`` is the folder of the generated
    drivers itself (for a run, ``generated_dir(run_folder)``); without one,
    :func:`generated_dir` is used with no run folder.

    The file is created atomically (a temporary file hard-linked to its
    name: of two processes, exactly one creates it, both import the same
    bytes) and never rewritten or touched afterwards; the last use is the
    stamp ``kelp_gen_drv_<fingerprint>.used``.  A module of that name already
    imported from the same file is reused.  Nothing is compiled here: the
    driver compiles at its first call, after :func:`before_compile`, so
    the physics it links is compiled from the code and values the name
    stands for.  If the file disappears between
    its creation and its import (a concurrent :func:`clean_generated`), the
    sequence is repeated once.  ``build`` never removes a file.

    Raises
    ------
    RuntimeError
        No folder (:func:`generated_dir`), or the folder cannot be created or
        written.
    ValueError
        ``fingerprint`` is not 32 lower-case hex digits; nothing is written then.
    """
    fp = fingerprint
    if not (isinstance(fp, str) and _FINGERPRINT_RE.match(fp)):
        raise ValueError(f"kelp: the fingerprint of a generated driver is 32 lower-case hex "
                         f"digits, got {fp!r}")
    if folder is None:
        folder = generated_dir()
    else:
        folder = _absolute(folder)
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
    The folder is ``folder`` (a run's ``kelp_generated`` folder), else
    ``$KELP_GENERATED_DIR``; there is no other default.  In that folder only:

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

    Raises
    ------
    ValueError
        No ``folder`` and ``KELP_GENERATED_DIR`` unset (or empty).
    """
    if folder is None:
        kelp_dir = os.environ.get("KELP_GENERATED_DIR", "")
        if not kelp_dir:
            raise ValueError("kelp: clean_generated needs a folder: pass the run's kelp_generated "
                             "folder or set KELP_GENERATED_DIR")
        folder = kelp_dir
    folder = _absolute(folder)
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
# Before a driver compiles
# ---------------------------------------------------------------------------


#: the Numba types of argument tuples, by :func:`_arg_key` of each argument
_TYPES_OF_KEYS: Dict[tuple, tuple] = {}
_TYPES_OF_KEYS_MAX = 1024


def _arg_key(a):
    """A key of ``a`` that fixes its Numba type: an array's class, dtype, number of
    dimensions, memory order, writeability and alignment, a NumPy scalar's class and
    dtype; None for any other value (typed afresh at every call)."""
    if isinstance(a, np.ndarray):
        f = a.flags
        return (type(a), a.dtype, a.ndim, f.c_contiguous, f.f_contiguous, f.writeable,
                f.aligned)
    if isinstance(a, np.generic):
        return (type(a), a.dtype)
    return None


def _arg_types(drive, args: Sequence[object]) -> tuple:
    """``tuple(drive.typeof_pyval(a) for a in args)``, remembered by the keys of the
    arguments (:func:`_arg_key`): the drivers of a step are called once per stage and
    block with arguments of the same types, and typing them each time costs more than
    the call itself on a small block."""
    keys = []
    for a in args:
        k = _arg_key(a)
        if k is None:
            return tuple(drive.typeof_pyval(a) for a in args)
        keys.append(k)
    keys = tuple(keys)
    got = _TYPES_OF_KEYS.get(keys)
    if got is None:
        got = tuple(drive.typeof_pyval(a) for a in args)
        if len(_TYPES_OF_KEYS) >= _TYPES_OF_KEYS_MAX:
            _TYPES_OF_KEYS.clear()
        _TYPES_OF_KEYS[keys] = got
    return got


def before_compile(drive, args: Sequence[object], fingerprint: str, source: str,
                   functions: Sequence[Callable], roots: Sequence[object] = ()) -> None:
    """Make a compile of a driver compile the physics its name stands for.

    Call it right before ``drive(*args)``.  ``drive`` is the driver's Numba
    dispatcher; ``fingerprint`` the name it was built under from ``source``,
    ``functions`` (its kernels) and ``roots`` (the template roots of its
    kind).  When the dispatcher has no compiled form for the types of
    ``args`` (always before its first call, a load from Numba's cache
    included; later, e.g., for a read-only array), the kernels are walked
    again: a changed name is refused, else
    :func:`~kelp.backends.numba.ops_numba.forget_compiled_physics` drops
    Numba's in-process compiled physics, so the compile that follows reads
    the current code and values.  Otherwise, and with
    ``NUMBA_DISABLE_JIT=1`` (``drive`` the Python function), nothing is done.

    Raises
    ------
    ValueError
        The physics code or a value it reads changed in memory after the
        driver was built.
    """
    overloads = getattr(drive, "overloads", None)
    if overloads is None:
        return
    if overloads and _arg_types(drive, args) in overloads:
        return
    now = fingerprint_from_walk(source, walk_for_driver(functions, roots))
    if now != fingerprint:
        raise ValueError(f"kelp: the physics code of driver {FILE_PREFIX}{fingerprint} changed in "
                         f"memory after the driver was built (now {FILE_PREFIX}{now}); build the "
                         f"driver again")
    ops_numba.forget_compiled_physics()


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

    Construction walks the kernels' code once (the closure and the
    fingerprint come from that walk), renders the source and builds the
    file (:func:`build`) in ``folder`` (the folder of the generated drivers
    itself, for a run ``generated_dir(run_folder)``; default
    :func:`generated_dir` without a run folder); the compiled code is made
    at the first call (or loaded from Numba's cache).  Before every call
    that compiles, :func:`before_compile` refuses physics changed in memory
    since the build and has the physics compiled afresh, so a driver never
    reuses code compiled for older values within one process.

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

    def __init__(self, kernels: Sequence[BoundKernel], layout: SumLayout, *,
                 folder: Optional[Path] = None) -> None:
        self.kernels = _check_kernels(kernels)
        self.layout = layout
        self._particle = _check_layout(layout)
        functions = [kernel.spec.function for kernel in self.kernels]
        code_walk = walk_for_driver(functions)
        self.closure = code_walk.closure
        self.source = _render(self.kernels, self._particle, self.closure)
        generated = build(self.source, fingerprint_from_walk(self.source, code_walk),
                          folder=folder)
        self.fingerprint = generated.fingerprint
        self.path = generated.path
        self.created = generated.created
        self.module = generated.module
        self.drive = generated.module.drive
        self._functions = tuple(functions)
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
            refused) where one is needed; at a call that compiles, physics
            changed in memory since the build (:func:`before_compile`).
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
        args = (active, offset, kernel_seed, *values, *arrays, out)
        before_compile(self.drive, args, self.fingerprint, self.source, self._functions)
        self.drive(*args)
        return out
