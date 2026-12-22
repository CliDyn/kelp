"""The fingerprint of the code Numba compiles for a generated driver, read from memory.

A generated driver is named by a hash of what Numba compiles when it builds
the driver: the code objects of every function reachable from the kernels,
the global values that code reads, the fixed overloads and draws of
:mod:`kelp.backends.numba.ops_numba`, and the library versions.  Nothing is
read from disk: a source file edited after its module was imported changes
nothing (the code in memory is what Numba compiles), and a value changed in
memory gives a new name, so no run computes with stale compiled physics.

:func:`walk` follows the code from a set of roots:

- a plain function gives its *code record* (bytecode, constants with nested
  code, names, counts, flags, exception table and qualified name; the file
  name, the first line and the line tables are left out, so a moved comment
  keeps the name) and its *environment*: every name its code (nested code
  included) loads with ``LOAD_GLOBAL``, looked up in its globals (else in
  ``builtins``, recorded by name, else recorded as unbound), the attribute
  names it loads (``LOAD_ATTR`` / ``LOAD_METHOD``), its defaults and its
  closure cells;
- a value is a number, a string, bytes, ``None``, a boolean, an exact tuple of
  these, a NumPy scalar or array (no object or structured dtype: the bytes of
  a structured value do not say which field is which), a plain function
  (walked), a Numba dispatcher of ``kelp`` (its options and its Python
  function, walked), a Numba intrinsic (its name and its definition, walked),
  a module (its name and the attributes of it the code names), an ``Enum``
  class or an ``IntEnum`` member; anything else is refused with a
  ``ValueError`` naming the kernel, the path and the type;
- NumPy, Numba, llvmlite, the standard library and ``builtins`` are never
  walked: what comes from them is recorded by its module and qualified name
  (their versions cover them); :mod:`kelp.api.ops` and its functions are
  recorded by name (Numba compiles their typing functions, fixed roots), the
  module's other attributes are not followed;
- a plain function with a Numba registration that
  :func:`kelp.backends.numba.ops_numba.register_physics_modules` did not
  make is refused (Numba would compile that registration, not the body);
  a Numba dispatcher outside ``kelp`` is refused, with a disk cache of its
  own or without (physics modules are written without Numba: its cache
  follows its own file only, and its compiled form in memory is never
  dropped).

:func:`fingerprint` hashes the library versions, the rendered source of the
driver and the walk of the kernels, the fixed roots of ``ops_numba`` and the
template roots of the driver kind into 32 hex digits.
"""
from __future__ import annotations

import builtins
import dis
import enum
import hashlib
import struct
import sys
import types
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import llvmlite
import numba
import numpy as np

from kelp.backends.numba import ops_numba

__all__ = ["STOP_PACKAGES", "CodeWalk", "fingerprint", "fingerprint_from_walk", "walk",
           "walk_for_driver"]

#: Packages never walked (besides the standard library and ``builtins``): what
#: comes from them is recorded by its module and qualified name
STOP_PACKAGES: Tuple[str, ...] = ("numpy", "numba", "llvmlite")

_OPS_MODULE = "kelp.api.ops"
_KELP_PREFIX = "kelp."
_ATTRIBUTE_OPS = frozenset({"LOAD_ATTR", "LOAD_METHOD"})
_VALID = ("numbers, strings, bytes, None, booleans, tuples of these, NumPy scalars and arrays "
          "(no object or structured dtype), functions, Numba dispatchers of kelp and modules")


@dataclass(frozen=True)
class CodeWalk:
    """The result of :func:`walk`."""
    digest: bytes                 # SHA-256 of the records (the versions not included)
    closure: Tuple[str, ...]      # sorted modules of the plain functions reached from the kernel roots
    n_functions: int              # functions and dispatchers recorded (a cost proxy for tests)


def _is_stop_module(name) -> bool:
    if not isinstance(name, str) or not name:
        return False
    top = name.partition(".")[0]
    return top in STOP_PACKAGES or top == "builtins" or top in sys.stdlib_module_names


def _qualified(obj) -> str:
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None) or "?"
    return f"{module}.{qualname}"


def _type_name(val) -> str:
    t = type(val)
    return t.__qualname__ if t.__module__ == "builtins" else f"{t.__module__}.{t.__qualname__}"


def _pack(*parts: bytes) -> bytes:
    """Length-prefixed concatenation."""
    return b"".join(len(p).to_bytes(8, "big") + p for p in parts)


def _strs(items) -> bytes:
    return _pack(*(str(s).encode("utf-8", "surrogatepass") for s in items))


def _scalar_bytes(val) -> Optional[bytes]:
    """The tagged bytes of a scalar value of the accepted kinds, else ``None``."""
    if val is None:
        return b"none"
    if type(val) is bool:
        return b"bool:" + (b"1" if val else b"0")
    if isinstance(val, np.generic):
        if not _plain_dtype(val.dtype):
            return None
        return b"np:" + _pack(val.dtype.str.encode(), val.tobytes())
    if type(val) is int:
        return b"int:" + val.to_bytes((val.bit_length() + 8) // 8 or 1, "big", signed=True)
    if type(val) is float:
        return b"float:" + struct.pack("<d", val)
    if type(val) is complex:
        return b"complex:" + struct.pack("<dd", val.real, val.imag)
    if type(val) is str:
        return b"str:" + val.encode("utf-8", "surrogatepass")
    if type(val) is bytes:
        return b"bytes:" + val
    return None


def _plain_dtype(dt: np.dtype) -> bool:
    """False for an object dtype and for a structured or void one (its
    ``dtype.str`` names only the item size, not the fields)."""
    return not dt.hasobject and dt.fields is None and dt.kind != "V"


def _const_bytes(val) -> bytes:
    """The bytes of a code constant: scalars, tuples, frozensets (items sorted
    by their bytes), ``Ellipsis`` and nested code (its code record)."""
    if isinstance(val, types.CodeType):
        return b"code:" + _code_bytes(val)
    if type(val) is tuple:
        return b"tuple:" + _pack(*(_const_bytes(v) for v in val))
    if type(val) is frozenset:
        return b"frozenset:" + _pack(*sorted(_const_bytes(v) for v in val))
    if val is Ellipsis:
        return b"ellipsis"
    scalar = _scalar_bytes(val)
    if scalar is None:  # pragma: no cover - the compiler makes no other constants
        return b"other:" + _type_name(val).encode() + b":" + repr(val).encode()
    return scalar


def _code_bytes(code: types.CodeType) -> bytes:
    """The code record: what Numba compiles from a code object.  The file
    name, the first line and the line tables are not part of it."""
    return _pack(
        code.co_code,
        _pack(*(_const_bytes(c) for c in code.co_consts)),
        _strs(code.co_names), _strs(code.co_varnames), _strs(code.co_freevars),
        _strs(code.co_cellvars),
        _strs((code.co_argcount, code.co_posonlyargcount, code.co_kwonlyargcount, code.co_nlocals,
               code.co_stacksize, code.co_flags)),
        getattr(code, "co_exceptiontable", b""),
        str(getattr(code, "co_qualname", code.co_name)).encode("utf-8", "surrogatepass"),
    )


def _codes(code: types.CodeType):
    """``code`` and every code object nested in its constants."""
    stack = [code]
    while stack:
        c = stack.pop()
        yield c
        stack.extend(k for k in c.co_consts if isinstance(k, types.CodeType))


def _names_loaded(code: types.CodeType) -> Tuple[List[str], frozenset]:
    """The ``LOAD_GLOBAL`` names (sorted) and the attribute names of ``code``
    and its nested code."""
    globals_: Set[str] = set()
    attrs: Set[str] = set()
    for c in _codes(code):
        for ins in dis.get_instructions(c):
            if ins.opname == "LOAD_GLOBAL":
                globals_.add(ins.argval)
            elif ins.opname in _ATTRIBUTE_OPS:
                attrs.add(ins.argval)
    return sorted(globals_), frozenset(attrs)


def _dispatcher_types():
    from numba.core.dispatcher import Dispatcher
    from numba.core.extending import _Intrinsic
    from numba.core.types import Type
    return Dispatcher, _Intrinsic, Type


class _Walker:
    """One walk: the records go into one SHA-256."""

    def __init__(self) -> None:
        from numba.core import types as nb_types
        from numba.core.registry import cpu_target

        self._hash = hashlib.sha256()
        self._memo: Dict[object, int] = {}
        self._keep: List[object] = []     # keeps memoised objects alive (the memo keys hold ids)
        self._active: Set[object] = set()
        self._active_modules: Set[int] = set()
        self._closure: Set[str] = set()
        self._in_kernels = False
        self._root = "?"
        self.n_functions = 0
        self._ordinal = 0
        self._nb_types = nb_types
        self._dispatcher, self._intrinsic, self._nb_type = _dispatcher_types()
        self._typing = cpu_target.typing_context
        # Numba refreshes before each compilation; a registration made since
        # the last one is seen only after a refresh
        self._typing.refresh()

    # -- records ----------------------------------------------------------

    def put(self, tag: bytes, data: bytes = b"") -> None:
        self._hash.update(tag + b"\0" + len(data).to_bytes(8, "big") + data)

    def digest(self) -> bytes:
        return self._hash.digest()

    def _refuse_value(self, path: str, val) -> ValueError:
        return ValueError(f"kelp: the compiled code of kernel {self._root} reaches {path} = "
                          f"{_type_name(val)}, a value the generated driver cannot fingerprint; "
                          f"valid: {_VALID}")

    def _memo_hit(self, key) -> bool:
        """Record a cycle (``key`` is being recorded) or a reference (it was
        recorded before, by its ordinal in the walk order) and return True;
        False when ``key`` is new.  A key is ``(kind, id, qualified name)``:
        the id stays internal, the record holds only the name or the ordinal."""
        if key in self._active:
            self.put(b"cycle", f"cycle:{key[2]}".encode("utf-8", "surrogatepass"))
            return True
        if key in self._memo:
            self.put(b"ref", str(self._memo[key]).encode())
            return True
        return False

    def _begin(self, key, obj) -> None:
        self._active.add(key)
        self._keep.append(obj)

    def _end(self, key) -> None:
        self._active.discard(key)
        self._memo[key] = self._ordinal
        self._ordinal += 1

    # -- roots -------------------------------------------------------------

    def kernel(self, fn: Callable) -> None:
        self._in_kernels = True
        self._root = _qualified(fn)
        self.put(b"kernel")
        self.value(fn, "", frozenset())
        self._in_kernels = False

    def root(self, obj) -> None:
        fn = getattr(obj, "py_func", None) or getattr(obj, "_defn", None) or obj
        self._root = _qualified(fn)
        self.put(b"root")
        self.value(obj, "", frozenset())

    def code_only(self, fn: Callable) -> None:
        """The code record of ``fn`` alone: no globals, defaults, closures or attributes."""
        self.put(b"code_only")
        self.n_functions += 1
        self.put(b"code", _code_bytes(fn.__code__))

    # -- values ------------------------------------------------------------

    def value(self, val, path: str, attrs: frozenset) -> None:
        """Record ``val``, reached at ``path``; ``attrs`` are the attribute
        names of the code that reached it (followed on a module)."""
        scalar = _scalar_bytes(val)
        if scalar is not None:
            self.put(b"value", scalar)
            return
        if type(val) is tuple:
            self.put(b"tuple", str(len(val)).encode())
            for i, item in enumerate(val):
                self.value(item, f"{path}[{i}]", attrs)
            return
        if isinstance(val, np.ndarray):
            if not _plain_dtype(val.dtype):
                raise self._refuse_value(path, val)
            # the strides too: a kernel may read the layout, and Numba
            # compiles each layout (C, Fortran, strided) on its own
            self.put(b"array", _pack(val.dtype.str.encode(), _strs(val.shape),
                                     _strs(val.strides), np.ascontiguousarray(val).tobytes()))
            return
        if isinstance(val, types.ModuleType):
            self.module(val, path, attrs)
            return
        if isinstance(val, types.FunctionType):
            self.function(val, path)
            return
        if isinstance(val, self._dispatcher):
            self.dispatcher(val, path)
            return
        if isinstance(val, self._intrinsic):
            self.intrinsic(val, path)
            return
        if isinstance(val, enum.IntEnum):
            self.put(b"intenum", _pack(_qualified(type(val)).encode(),
                                       _scalar_bytes(int(val))))
            return
        if isinstance(val, type) and issubclass(val, enum.Enum) and not _is_stop_module(
                val.__module__):
            self.enum_class(val, path)
            return
        if isinstance(val, self._nb_type):
            self.put(b"numba_type", str(val).encode("utf-8", "surrogatepass"))
            return
        if isinstance(val, np.ufunc):
            self.put(b"stop", f"numpy.{val.__name__}".encode())
            return
        if (isinstance(val, (type, types.BuiltinFunctionType, types.BuiltinMethodType))
                and _is_stop_module(getattr(val, "__module__", None))):
            self.put(b"stop", _qualified(val).encode("utf-8", "surrogatepass"))
            return
        raise self._refuse_value(path, val)

    def module(self, mod: types.ModuleType, path: str, attrs: frozenset) -> None:
        name = mod.__name__
        if _is_stop_module(name):
            self.put(b"stop_module", name.encode())
            return
        if name == _OPS_MODULE:            # by name, as its functions: never its typing imports
            self.put(b"by_name", name.encode())
            return
        if id(mod) in self._active_modules:
            self.put(b"cycle", f"cycle:{name}".encode("utf-8", "surrogatepass"))
            return
        self._active_modules.add(id(mod))
        try:
            self.put(b"module", name.encode("utf-8", "surrogatepass"))
            namespace = vars(mod)          # never getattr: a lazy __getattr__ is not run
            for attr in sorted(a for a in attrs if a in namespace):
                val = namespace[attr]
                self.put(b"attr", attr.encode("utf-8", "surrogatepass"))
                sub = f"{path} . {attr!r}"
                if isinstance(val, types.ModuleType):
                    self.module(val, sub, attrs)   # re-entered with the current names, never memoised
                    continue
                key = ("attr", id(mod), f"{name}.{attr}")
                if self._memo_hit(key):
                    continue
                self._begin(key, mod)
                self.value(val, sub, attrs)
                self._end(key)
        finally:
            self._active_modules.discard(id(mod))

    def enum_class(self, cls, path: str) -> None:
        key = ("obj", id(cls), _qualified(cls))
        if self._memo_hit(key):
            return
        self._begin(key, cls)
        self.put(b"enum", _qualified(cls).encode("utf-8", "surrogatepass"))
        for name in sorted(cls.__members__):
            self.put(b"member", name.encode("utf-8", "surrogatepass"))
            self.value(cls.__members__[name].value, f"{path} . {name!r}", frozenset())
        self._end(key)

    def _check_registration(self, fn: types.FunctionType) -> None:
        """Refuse ``fn`` when Numba has a registration for it that
        ``register_physics_modules`` did not make."""
        try:
            ty = self._typing.resolve_value_type(fn)
        except ValueError:
            return                         # no registration: the body is what Numba compiles
        own = (isinstance(ty, self._nb_types.Function) and len(ty.templates) == 1
               and ops_numba._REGISTERED.get(id(fn)) is fn)
        if not own:
            raise ValueError(
                f"kelp: the kernel {self._root} reaches {_qualified(fn)}, which has a Numba "
                "overload or jitable registration of its own; physics modules are written with "
                "kelp.api.ops only (no Numba in physics code)")

    def function(self, fn: types.FunctionType, path: str, *, registered: bool = True) -> None:
        """A plain function: its code record and its environment.  ``registered``
        is false for the Python function of a dispatcher or an intrinsic
        (Numba compiles the dispatcher, not a registration of the function)."""
        module = fn.__module__
        if _is_stop_module(module) or module == _OPS_MODULE:
            self.put(b"by_name", _qualified(fn).encode("utf-8", "surrogatepass"))
            return
        if registered and self._in_kernels and isinstance(module, str) and module:
            self._closure.add(module)
        key = ("obj", id(fn), _qualified(fn))
        if self._memo_hit(key):
            return
        if registered:
            self._check_registration(fn)
        self._begin(key, fn)
        self.n_functions += 1
        self._walk_function(fn, path)
        self._end(key)

    def _walk_function(self, fn: types.FunctionType, path: str) -> None:
        code = fn.__code__
        self.put(b"function")
        self.put(b"code", _code_bytes(code))
        names, attrs = _names_loaded(code)
        self.put(b"attrs", _strs(sorted(attrs)))
        prefix = f"{path} -> " if path else ""
        namespace = fn.__globals__
        for name in names:
            if name in namespace:
                self.put(b"global", name.encode("utf-8", "surrogatepass"))
                self.value(namespace[name], f"{prefix}global {name!r}", attrs)
            elif hasattr(builtins, name):
                self.put(b"builtin", name.encode("utf-8", "surrogatepass"))
            else:
                self.put(b"unbound", name.encode("utf-8", "surrogatepass"))
        if fn.__defaults__ is not None:
            self.put(b"defaults", str(len(fn.__defaults__)).encode())
            for i, val in enumerate(fn.__defaults__):
                self.value(val, f"{prefix}default {i}", attrs)
        if fn.__kwdefaults__:
            for name in sorted(fn.__kwdefaults__):
                self.put(b"kwdefault", name.encode("utf-8", "surrogatepass"))
                self.value(fn.__kwdefaults__[name], f"{prefix}default {name!r}", attrs)
        for name, cell in zip(code.co_freevars, fn.__closure__ or ()):
            try:
                contents = cell.cell_contents
            except ValueError:
                self.put(b"empty_cell", name.encode("utf-8", "surrogatepass"))
                continue
            self.put(b"cell", name.encode("utf-8", "surrogatepass"))
            self.value(contents, f"{prefix}closure {name!r}", attrs)

    def dispatcher(self, disp, path: str) -> None:
        py_func = disp.py_func
        if _is_stop_module(getattr(py_func, "__module__", None)):
            self.put(b"stop", _qualified(py_func).encode("utf-8", "surrogatepass"))
            return
        if not str(py_func.__module__).startswith(_KELP_PREFIX):
            raise ValueError(
                f"kelp: the kernel {self._root} reaches {_qualified(py_func)}, a Numba "
                "dispatcher defined outside kelp; physics modules are written with "
                "kelp.api.ops only (no Numba in physics code): write it as a plain function "
                "(the driver compiles it under its fingerprint)")
        key = ("obj", id(disp), _qualified(py_func))
        if self._memo_hit(key):
            return
        self._begin(key, disp)
        self.n_functions += 1
        self.put(b"dispatcher")
        options = disp.targetoptions
        for name in sorted(options):
            self.put(b"option", name.encode())
            self._option(options[name], f"{path} option {name!r}")
        self.function(py_func, path, registered=False)
        self._end(key)

    def _option(self, val, path: str) -> None:
        if isinstance(val, dict):
            self.put(b"dict", str(len(val)).encode())
            for k in sorted(val, key=str):
                self.put(b"key", str(k).encode("utf-8", "surrogatepass"))
                self._option(val[k], f"{path}[{k!r}]")
            return
        self.value(val, path, frozenset())

    def intrinsic(self, intr, path: str) -> None:
        key = ("obj", id(intr), str(getattr(intr, "_name", "?")))
        if self._memo_hit(key):
            return
        self._begin(key, intr)
        self.put(b"intrinsic", str(intr._name).encode("utf-8", "surrogatepass"))
        self.function(intr._defn, path, registered=False)
        self._end(key)

    def closure(self) -> Tuple[str, ...]:
        return tuple(sorted(m for m in self._closure
                            if m != _OPS_MODULE and not _is_stop_module(m)))


def walk(kernels: Sequence[Callable], roots: Sequence[object] = (),
         code_only: Sequence[Callable] = ()) -> CodeWalk:
    """Walk the code Numba compiles from ``kernels`` and ``roots``.

    Parameters
    ----------
    kernels : sequence of functions
        The bound kernels' functions, in bound order; walked fully.  The
        closure is formed from them.
    roots : sequence
        Further functions, dispatchers or intrinsics, walked fully.
    code_only : sequence of functions
        Code records only (bytecode, constants, names, nested code); no
        globals, defaults, closures or attributes followed.

    Returns
    -------
    CodeWalk

    Raises
    ------
    ValueError
        A value the walk cannot fingerprint, a function with a Numba
        registration of its own, or a Numba dispatcher outside ``kelp``.
    """
    walker = _Walker()
    for fn in kernels:
        walker.kernel(fn)
    for obj in roots:
        walker.root(obj)
    for fn in code_only:
        walker.code_only(fn)
    return CodeWalk(digest=walker.digest(), closure=walker.closure(),
                    n_functions=walker.n_functions)


def walk_for_driver(kernels: Sequence[Callable], roots: Sequence[object] = ()) -> CodeWalk:
    """:func:`walk` of ``kernels``, the fixed roots of ``ops_numba`` (the
    typing functions walked fully, ``_overload`` and
    ``register_physics_modules`` as code records only) and ``roots`` (the
    template roots of the driver kind)."""
    return walk(kernels, roots=tuple(ops_numba.fingerprint_roots()) + tuple(roots),
                code_only=ops_numba.fingerprint_code_roots())


def fingerprint_from_walk(source: str, code_walk: CodeWalk) -> str:
    """32 hex digits: the library versions, ``source`` and ``code_walk.digest``,
    as length-prefixed records into one SHA-256."""
    h = hashlib.sha256()

    def put(tag: bytes, data: bytes) -> None:
        h.update(tag + b"\0" + len(data).to_bytes(8, "big") + data)

    put(b"python", sys.version.encode("utf-8", "surrogatepass"))
    put(b"cache_tag", str(sys.implementation.cache_tag).encode())
    put(b"numba", numba.__version__.encode())
    put(b"llvmlite", llvmlite.__version__.encode())
    put(b"numpy", np.__version__.encode())
    put(b"source", source.encode("utf-8"))
    put(b"walk", code_walk.digest)
    return h.hexdigest()[:32]


def fingerprint(source: str, kernels: Sequence[Callable], roots: Sequence[object] = ()) -> str:
    """32 hex digits: versions, the rendered source, the walk of the kernels and roots (ops_numba's
    fixed roots always included: fingerprint_roots() walked fully, fingerprint_code_roots() as code
    records only)."""
    return fingerprint_from_walk(source, walk_for_driver(kernels, roots))
