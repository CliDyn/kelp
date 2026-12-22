# Developer notes — kernel operations and compiled drivers (`api/ops.py`, `backends/`)

> **Covers:** `api/ops.py` (scalar operations and counter-based draws for module kernels, Python reference bodies), `backends/numba/ops_numba.py` (Numba implementations, bit contract, unfused C-library wrappers, `register_physics_modules`), `backends/numba/driver_gen.py` (kernel binding, summed-scalar driver generation, import closure, source fingerprinting, generated-file cache, explicit cleanup), and the optional JAX cross-backend test (`tests/test_physics_conformance_jax.py`).
> **Does not cover:** the `Module` protocol, `KernelSpec`, registry, resource graph, capability matrix, and the five AST rules for module authors ([engine.md](engine.md)); core counter-based RNG and diffusion/beaching kernels ([numerics.md](numerics.md)); the surrounding step loop ([tracking.md](tracking.md)).
> **Code:** `src/kelp/api/ops.py:select`, `src/kelp/api/ops.py:fori_loop`, `src/kelp/api/ops.py:rng_normal`, `src/kelp/backends/numba/ops_numba.py:register_physics_modules`, `src/kelp/backends/numba/driver_gen.py:bind_kernel`, `src/kelp/backends/numba/driver_gen.py:render_sum_driver`, `src/kelp/backends/numba/driver_gen.py:kernel_closure`, `src/kelp/backends/numba/driver_gen.py:fingerprint`, `src/kelp/backends/numba/driver_gen.py:generated_dir`, `src/kelp/backends/numba/driver_gen.py:build`, `src/kelp/backends/numba/driver_gen.py:clean_generated`, `src/kelp/backends/numba/driver_gen.py:SumDriver` (authoritative implementation).
> **Verified at:** see `docs/doc_map.yaml` (stamped via check_doc_sync --bless).

Developer notes, level 2 — index: [README.md](README.md).

## Scalar operations (`api/ops.py`)

- **Submodule and imports:** `kelp.api.ops` is not re-exported from `kelp.api`; module code imports it as `from kelp.api import ops` (or `import kelp.api.ops as ops`). It imports only the standard library (`math`, `typing`) and never loads `kelp.backends`.
- **Exports (`__all__`):**
  - `MATH_NAMES` (22, in order): `select`, `abs`, `sqrt`, `cbrt`, `exp`, `log`, `log10`, `pow`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan2`, `tanh`, `erfc`, `floor`, `minimum`, `maximum`, `clip`, `isfinite`, `fori_loop`.
  - `RNG_NAMES` (5, in order): `comp_code`, `rng_hash`, `rng_uniform01`, `rng_uniform_pair`, `rng_normal`.
  - `KERNEL_NAMES = MATH_NAMES + RNG_NAMES` (27 names: everything a kernel may call as `ops.<name>`).
- **Signatures:**
  - Unary math `f(x)`: `abs`, `sqrt`, `cbrt`, `exp`, `log`, `log10`, `sin`, `cos`, `tan`, `asin`, `acos`, `tanh`, `erfc`, `floor`, `isfinite(x) -> bool`.
  - Binary and ternary math: `pow(x, y)`, `atan2(y, x)`, `minimum(a, b)`, `maximum(a, b)`, `clip(x, lo, hi)`, `select(cond, a, b)`.
  - Fixed-count or value-bounded loop: `fori_loop(lower: int, upper: int, body: Callable[[int, Any], Any], init: Any) -> Any`, where `body(i, carry) -> carry` is a top-level function of the same physics module with two positional parameters and `carry` is a float or a tuple of scalars whose types do not change across iterations.
  - Component code and counter-based draws:
    - `comp_code(sub_step, stream_id, module_id) -> int`
    - `rng_hash(k0, k1, k2, k3, k4) -> int`
    - `rng_uniform01(seed, real_id, pid, step, code) -> float`
    - `rng_uniform_pair(seed, real_id, pid, step, code) -> Tuple[float, float]`
    - `rng_normal(seed, real_id, pid, step, code) -> float`
- **Python reference semantics:**
  - Executed when a kernel is called from Python or with `NUMBA_DISABLE_JIT=1`.
  - Math functions delegate to `math.<name>` (`math.cbrt`, `math.pow` — never `**`, which returns a complex number for a negative base with a non-integer exponent — `math.erfc`, ...); a Python `float` or `int` argument goes in as is, so the body computes in double precision also for a float32 argument; `abs` delegates to `builtins.abs`, and of an integer or a boolean (a `numbers.Integral`, or anything not a `numbers.Real`: `bool`, NumPy integers and NumPy booleans) returns `float(abs(int(x)))`, so the magnitude of `-2**63` is exact and a comparison of particle inputs (a NumPy boolean under `NUMBA_DISABLE_JIT=1`) gives the same float as compiled.
  - `select(cond, a, b)` evaluates `a if cond else b` (Python evaluates both value arguments before the call, so keep both finite).
  - `minimum(a, b)` is `a if (a <= b or a != a) else b` and `maximum(a, b)` is `a if (a >= b or a != a) else b` (NaN-propagating); `clip(x, lo, hi)` is `minimum(maximum(x, lo), hi)`.
  - `floor(x)` returns a `float`, preserving the sign of `±0.0` and passing `±inf` and `NaN` through (`math.floor` returns an `int` and raises on non-finite values).
  - `fori_loop` runs `for i in range(lower, upper): carry = body(i, carry)` and returns `carry`.
  - **Domain-error rule:** where a formula is not defined (`log(0.0)`, `sqrt(-1.0)`, `exp(1000.0)`, `pow(-8.0, 1/3)`, `sin(inf)`, division by zero), the Python reference raises (`ValueError`, `OverflowError`, `ZeroDivisionError`), while compiled Numba code returns `NaN` or `±inf` (and raises the same exception type under `NUMBA_DISABLE_JIT=1`). This makes an unguarded branch of `ops.select` fail loudly in Python.
  - **Draws:** `comp_code` masks each argument with `int(x) & (2**64 - 1)` and returns `((s << 32) | (t << 16) | m) & (2**64 - 1)` as a Python `int` without range checks (matching the compiled `kelp.api.comp_code`; `kelp.numerics.rng.comp_code_py` is the checked form). `rng_hash` masks all five keys to 64 bits and runs the keyed SplitMix64 chain (`_SM_GAMMA`, `_SM_MIX1`, `_SM_MIX2`, matching `numerics/diffusion.py:_philox_uint64`). `rng_uniform01` computes `float(h >> 11) * 2**-53` in `[0, 1)`. `rng_uniform_pair` computes `(float((h >> 32) & 0xFFFFFFFF) * 2**-32 + 2**-33, float(h & 0xFFFFFFFF) * 2**-32 + 2**-33)` in `(0, 1)`, high 32 bits first. `rng_normal` computes Box-Muller `math.sqrt(-2.0 * math.log(u1)) * math.cos((2.0 * math.pi) * u2)`.

## Numba implementations (`backends/numba/ops_numba.py`)

- **Import timing and boundaries:** `kelp.backends` (`backends/__init__.py`, `backends/numba/__init__.py`) is imported only when a driver of module kernels is built: `driver_gen.py` imports `ops_numba` at module level and every generated driver imports `ops_numba`. `import kelp`, `import kelp.api`, `import kelp.api.ops`, a run, and `kelp info` without module kernels never load `kelp.backends` (pinned statically and in a fresh interpreter by `tests/test_import_boundaries.py` and `tests/test_api_surface.py::test_ops_import_is_light`). From `kelp`, `ops_numba.py` imports only `kelp.api.ops` and `kelp.numerics.diffusion`.
- **Registrations:** importing `ops_numba` registers one Numba `overload` per name of `ops.KERNEL_NAMES`. `OVERLOADED: FrozenSet[str]` records every registered name and equals `frozenset(ops.KERNEL_NAMES)`; `UNFUSED: Tuple[str, ...] = ("sin", "cos", "pow")`.
- **Bit contract** ("bitwise" = equal `uint64` views of the `float64` results, or both `NaN` with payload/sign unspecified; `-0.0` and `+0.0` distinct unless stated; pinned by `tests/test_api_ops.py`):

| Name | Compiled form (`ops_numba.py`) | Contract against the Python body / core |
|---|---|---|
| `select` | `a if cond else b` | bitwise |
| `abs` | `abs(x)`; of an integer or a boolean `abs(np.float64(x))` | bitwise; an integer or boolean argument gives a float, as the Python body does, exact for `-2**63`, and `abs(x > 0.0) + abs(x > -1.0)` is `2.0` with the JIT on and off (`test_abs_of_an_integer_is_a_float`) |
| `sqrt`, `exp`, `log`, `log10`, `tan`, `asin`, `acos`, `atan2`, `tanh`, `erfc`, `isfinite` | `math.<name>(np.float64(x))` lowering (arguments widened first, so a float32 argument is computed in double precision as in the body) | bitwise wherever the Python body returns (`isfinite` as `bool`), for float64, float32 and integer arguments (`test_float32_and_integer_arguments_follow_the_body`); where Python raises a domain error, `NaN` or `±inf` (same exception type under `NUMBA_DISABLE_JIT=1`) |
| `cbrt` | external libm `cbrt` via Numba `intrinsic` `_libm_cbrt` (argument cast to double) | bitwise for every float, negatives included |
| `sin`, `cos`, `pow` | libm via private `noinline` `optnone` LLVM wrappers (`_unfused_sin`, `_unfused_cos`, `_unfused_pow`) | bitwise wherever Python returns; `sin` and `cos` of one argument are never merged into `sincos`; `pow` with constant operands is never rewritten |
| `floor` | `np.floor(np.float64(x))` | bitwise, signed zeros and `±inf`/`NaN` included; an integer argument gives a float, as the Python body does (`test_floor_of_an_integer_is_a_float`) |
| `minimum`, `maximum`, `clip` | same conditional expressions (`clip` calls `ops.minimum(ops.maximum(x, lo), hi)`) | bitwise, NaN-propagating; the sign of a zero result from inputs `(0.0, -0.0)` is unspecified |
| `fori_loop` | same `for` loop | follows the body's contract (tested for counts 0, 1, 5, 17, non-zero lower bound, float and tuple carry) |
| `comp_code` | inline `np.uint64` shifts and OR (no call to `numerics/rng.py:comp_code`) | equal to `int(rng.comp_code(...))` for all arguments in `[0, 2**64)` and to `rng.comp_code_py(...)` inside its domain |
| `rng_hash` | `diffusion._philox_uint64` with five `np.uint64` arguments | equal to `int(diffusion._philox_uint64(...))` |
| `rng_uniform01` | `float(h >> np.uint64(11)) * _INV_2_53` from `_philox_uint64` | bitwise equal to `beaching._u01(...)` |
| `rng_uniform_pair` | `diffusion._uint64_to_two_uniforms(_philox_uint64(...))` | bitwise equal, element for element |
| `rng_normal` | `math.sqrt(-2.0 * math.log(u1)) * _unfused_cos(_TWO_PI * u2)` | bitwise equal to `diffusion._standard_normal(...)` |

- **Unfused wrappers and why:**
  - `cbrt`: Numba has no `math.cbrt` lowering, and its `np.cbrt` goes through `pow`, which is not C `cbrt` bit for bit (a `pow` form of the overload is red on negatives and most positives in `test_math_ops_bitwise[cbrt]`); `_libm_cbrt` calls C `cbrt` directly.
  - `sin`, `cos`, `pow`: `_wrapper(module, name, nargs)` creates an internal LLVM function `kelp_ops_unfused_<name>` with both `noinline` and `optnone` attributes that calls the C library function directly.
  - **`sincos` exception:** in a plain Numba-compiled function that calls both `math.sin(x)` and `math.cos(x)` on the same argument, LLVM merges both calls into one glibc `sincos(x)`, which differs from separate `sin`/`cos` by 1 ulp on a small share of arguments — measured on glibc 2.28 over 200,000 uniform arguments in `[-1e4, 1e4]` plus 9 edge values (`tests/test_api_ops.py::test_sin_cos_never_fused`): 257 arguments differ (126 in `sin`, 131 in `cos`, about 0.06–0.07 % per function), every difference matching glibc `sincos`. Routing `sin` and `cos` through the unfused wrappers yields 0 differences.
  - **`pow` constant operands:** without the wrapper, LLVM rewrites `pow` with certain constant operands (on this platform, exponent `0.5` is rewritten to `sqrt` and literal base `2.0` to `exp2`, changing bits; exponents `-1.0`, `2.0`, and `3.0` remain bitwise on the tested grid). The `optnone` attribute stops interprocedural constant propagation into the wrapper when called directly with a literal base or exponent (pinned on `_unfused_pow(2.0, x)` in `test_pow_constant_exponents[2^x]`, where `noinline` alone produces 128 mismatches out of 200,000 vs 0 with `optnone`).
  - **Intel SVML condition:** the bit contract holds when Intel SVML is off (`numba.core.config.USING_SVML` false). With Intel SVML installed, vectorised loops may dispatch to SVML math; set `NUMBA_DISABLE_INTEL_SVML=1` to disable it (the existing core kernels have the same exposure).
- **Draws and core cache reuse:** the draw overloads invoke `numerics/diffusion.py:_philox_uint64` with five `np.uint64` arguments and `numerics/diffusion.py:_uint64_to_two_uniforms` with one `np.uint64` — the exact signatures already compiled by `numerics/diffusion.py` and `numerics/beaching.py` — so no new specialization of a core callee is added to Numba's on-disk cache. `comp_code` is computed inline so `numerics/rng.py:comp_code` gets no compiled caller.
- **`register_physics_modules(names: Sequence[str]) -> None`:**
  - Refuses a bare `str` with `TypeError`.
  - Imports each module with `importlib.import_module(name)` and registers every plain top-level function defined in that module (`inspect.isfunction(obj) and obj.__module__ == name`, skipping imported functions) with `numba.extending.register_jitable(inline="never")`.
  - Tracks registered functions in `_REGISTERED: Dict[int, Callable]` so repeated calls are idempotent and object ids are not reused while registered. The module attribute remains the plain Python function, so calls from Python still execute the Python reference.

## Generated drivers (`backends/numba/driver_gen.py`)

Writes the particle loop calling one or more module kernels as a Python module in a generated-files folder, imports it, and lets Numba compile it with `cache=True`. Exports `FILE_PREFIX = "kelp_gen_drv_"`, `CLEANUP_AGE_DAYS = 30`, `FIXED_DEPENDENCIES`, `PER_CALL_SCALARS`, `PER_KERNEL_INPUTS`, `DERIVED_INPUTS`, `BoundKernel`, `Generated`, `SumDriver`, `SumLayout`, `bind_kernel`, `build`, `clean_generated`, `fingerprint`, `generated_dir`, `hashed_modules`, `kernel_closure`, `render_call`, and `render_sum_driver`.

- **`bind_kernel(spec: KernelSpec, module_id: int) -> BoundKernel`:**
  - Validates `spec.function` and `module_id` before any file is written (`spec.hook` is not read: the driver template chooses the hook).
  - Refuses with `ValueError("kelp: kernel <module>.<qualname>: <rule>")` when:
    - `fn` is not a plain Python function (`types.FunctionType` — refuses Numba dispatchers, builtins, `functools.partial`);
    - `fn` is a lambda (`__name__ == "<lambda>"`), nested function, or method (`__qualname__ != __name__`);
    - `fn.__module__ == "__main__"`, a module name that is not a dotted Python name (not a `str` — `None` for a function made with empty globals — or a part that is not an identifier, is a keyword, or is changed by the NFKC normalization the parser applies to identifiers: `ocean-buoyancy` and a name with the KELVIN SIGN U+212A are refused), a function name that fails the same test, or `getattr(sys.modules.get(fn.__module__), fn.__name__, None) is not fn` (the generated `import` and call must parse);
    - `fn` has `*args`, `**kwargs`, keyword-only parameters, or any default argument;
    - `len(spec.inputs) != len(params)`;
    - `module_id` is not an integer (`bool` and `np.bool_` refused) or is outside `[MODULE_ID_MIN, 2**16)` (`[32, 65536)`).
- **Layout and input vocabulary:**
  - Only the summed-scalar layout (`SumLayout(particle=(...))`, `render_sum_driver`, `SumDriver`) is built in this version (matching a single summed float output such as `vertical_velocity` in a later version). Tuple-output hooks, property writes (`init_particles`), and status proposals (`post_step`) will be added with their consumers in later versions; `bind_kernel`, `render_call`, `kernel_closure`, `fingerprint`, and `build` are shared pieces, and the ops and AST rules already support tuple returns and tuple `fori_loop` carries.
  - Input vocabulary of the summed-scalar driver (`render_call` refuses any unknown input name, listing all valid names):
    - Per-particle `float64` arrays: the names in `SumLayout.particle` (`p_<j>[i]`). Duplicate names, non-`str` names, or names colliding with any per-call, per-kernel, or derived input name are refused.
    - `PER_CALL_SCALARS` (`MappingProxyType`, in argument order): `t` (`float64`), `dt` (`float64`), `time_dir` (`float64`), `g` (`uint64`), `real_id` (`uint64`), `dt_sub` (`float64`), `sub_step` (`uint64`) — rendered as `s_<name>`; only scalars read by at least one kernel appear in the generated function signature.
    - `PER_KERNEL_INPUTS = ("seed", "module_id")`: `seed` reads `kernel_seed[k]` (passed at call time so changing seeds never creates new driver files), and `module_id` is rendered as `np.uint64(<module_id>)`.
    - `DERIVED_INPUTS = ("pid",)`: formed inside the loop as `pid = np.uint64(pid_offset) + np.uint64(i)`.
    - Hook-specific inputs (`const.<name>`, `lon_geo`/`lat_geo`, `seed_column_<k>`, `z_refl`, `n_j2000`, `status*`, `reason*`, `release_g`) will be added with their consumers in later versions.
  - An empty kernel sequence or any kernel whose `len(spec.outputs) != 1` is refused (`ValueError`).
- **Rendered source and sum order (`render_sum_driver`, `render_call`):**
  - Deterministic Python source importing `numpy as np`, `njit, prange` from `numba`, `ops_numba as _ops_numba`, and each kernel module in first-use order (`_m0`, `_m1`, ...); calls `_ops_numba.register_physics_modules(<sorted closure>)`; binds `_k0`, `_k1`, ...; defines `drive(active, pid_offset, kernel_seed, <s_...>, <p_...>, out)` decorated with `njit(parallel=True, cache=True)` (no `fastmath`, default error model).
  - Inside `for i in prange(out.shape[0])`: if `active[i]`, computes `pid = np.uint64(pid_offset) + np.uint64(i)`, accumulates `acc = _k0(...)` followed by `acc = acc + _k<j>(...)` in kernel order (part of the bit contract; starting from `acc = _k0(...)` rather than `0.0` preserves a `-0.0` result), and writes `out[i] = acc`; otherwise writes `out[i] = 0.0`.
- **Import closure (`kernel_closure`) and source requirement:**
  - Starts from `[fn.__module__ for fn in functions]` and walks every `import` and `from ... import` in every scope of each module's parsed `.py` file, without importing unimported modules (specs come from `sys.modules` or `importlib.util.find_spec`, which imports at most the parent package).
  - Relative imports resolve against `spec.parent`.
  - Follow rule: follow a target only when its top-level package equals the visiting module's top-level package and it is not `kelp.api` or under `kelp.api`; stop at everything else (standard library, third-party packages, other top-level packages, `kelp.api`). A plain top-level module (no dot) follows nothing.
  - For `from P import n`, the stop rule is checked on `P` first; only when `P` is followed and is a package (`spec.submodule_search_locations is not None`) is `P.n` probed via `_spec_of`; the target is `P.n` if it exists as a module or subpackage and `P` otherwise, and the stop rule is checked again on that target, so `from kelp import api` and `from .. import api` in a module of `kelp` stop at `kelp.api` as `import kelp.api` does (`test_closure_walk_stops_at_a_submodule_named_in_from_import`). Returns the sorted tuple of visited module names.
  - **No-source refusal:** every visited module and every module in `FIXED_DEPENDENCIES` must have a spec whose `origin` is an existing `.py` file; otherwise `ValueError("kelp: the kernel module <name> has no Python source file (<origin>); ...")` is raised before any file is written.
  - **Two more refusals before any file is written** (both only for modules already loaded):
    - in `SumDriver`, before rendering: a Numba dispatcher with a disk cache of its own (`@njit(cache=True)`; a dispatcher without `cache=True` is accepted) that is defined in a module of the closure and that a kernel may call — named in the code of a kernel (nested code objects included), or of a plain function of the closure or the `py_func` of a closure dispatcher it reaches by name; an attribute of a closure module counts when the code names both the module and the attribute (`helpers.scale(x)`). Its cache is keyed by its own file, so an edit of a module it reads would not reach it while the driver's fingerprint changes — `ValueError("kelp: the kernel module <name> defines the compiled function '<f>' with a disk cache of its own (...) that a kernel calls; ...")`. A cached dispatcher the kernels never name (Python-side setup in the same module) is accepted (`test_build_refuses_a_module_with_a_dispatcher`; with `NUMBA_DISABLE_JIT=1` `njit` returns the plain function and nothing is refused);
    - in `build`, before the fingerprint: a module of `hashed_modules(closure)` or of `FIXED_DEPENDENCIES` whose bytecode file (`spec.cached`) Python accepts for the current source by its own rule — a timestamp file whose recorded mtime (whole seconds) and size match the source; a hash-based file whose hash matches when the interpreter's policy (`_imp.check_hash_based_pycs`: `default` checks checked files, `always` checks both kinds, `never` none) checks it, else unchecked — but whose code differs from `compile(<source bytes>)` (the source was rewritten at the same size within the same second): the compiled driver would hold the stale code under the new source's fingerprint, for good — `ValueError("kelp: the kernel module <name> was loaded from the bytecode file <pyc>, which does not match its source ...; remove that file and start again")` (`test_build_refuses_code_loaded_from_stale_bytecode`, `test_stale_bytecode_follows_the_interpreter_policy`, `test_stale_bytecode_check_covers_the_fixed_dependencies`). The check reads the file on disk at build time, not the code in memory.
- **Fingerprint (`fingerprint`):**
  - First 32 hex digits of SHA-256 over length-prefixed records `tag + b"\0" + len(data).to_bytes(8, "big") + data`, in this order:
    1. `b"numba"` → `numba.__version__.encode()`
    2. `b"source"` → `source.encode("utf-8")`
    3. `b"module:" + name.encode()` → raw bytes of each `.py` file for `name` in `sorted(set(hashed_modules(closure)) | set(FIXED_DEPENDENCIES))`, where `FIXED_DEPENDENCIES = ("kelp.api.ops", "kelp.backends.numba.driver_gen", "kelp.backends.numba.ops_numba", "kelp.numerics.diffusion")` (pinned against the backend's actual `kelp` imports by `tests/test_driver_gen.py::test_fixed_dependencies_cover_the_backend`).
  - `hashed_modules(closure)` is the closure plus every package above one of its modules and what such a package imports (by the rules of `kernel_closure`), to a fixed point; a namespace package (no `__init__.py`) is left out. A package initializer runs before its submodules and may set what a kernel reads (`physics.SCALE = 2.0` in `__init__.py`, possibly from a module only the initializer imports, or a scalar exported under the name of a submodule), also when the kernel module imports nothing from it (`test_fingerprint_follows_the_package_initializers`). The closure itself (what `register_physics_modules` registers) is unchanged. `kelp/__init__.py` imports nothing at module level, so a kernel module inside `kelp` adds only that file.
  - The Python version is not hashed (Numba's cache filenames already include it), nor is the folder path.
  - **Known limit:** the fingerprint reads `.py` bytes from disk when the driver is built, so editing a physics source between importing its module and building the driver would cache the imported code under the new source's hash. **Edit a physics source only when no run is starting.**
- **Folder chain (`generated_dir`), atomic create (`build`), stamps, and concurrency:**
  - `generated_dir()` (checked on every call; empty environment variable = unset; expanded and resolved; created with `mkdir(parents=True, exist_ok=True)`):
    1. `$KELP_GENERATED_DIR`, else
    2. `$NUMBA_CACHE_DIR/kelp_generated`, else
    3. `kelp/generated` under `$XDG_CACHE_HOME` (defaulting to the `.cache` folder of the home folder).
  - `build(source, closure, *, folder=None) -> Generated(path, module, fingerprint, created)`:
    - Target file is `<folder>/kelp_gen_drv_<fingerprint>.py`. If absent, writes UTF-8 source to a temporary file (`tempfile.mkstemp(..., suffix=".tmp", dir=folder)`), sets permissions to `0o644`, links it atomically with `os.link(tmp, path)` (`FileExistsError` means another process won and wrote identical bytes → `created = False`), and always unlinks `tmp` in `finally`.
    - **The generated `.py` file is never rewritten or touched after creation:** Numba's cache index records `(st_mtime, st_size)` of the source file and treats any mtime change as stale, which would force recompilation on every reuse.
    - Last use is tracked in a separate stamp file `<folder>/kelp_gen_drv_<fingerprint>.used` (`os.utime`, or created with `0o644` if absent). On reuse (`created=False`), `PermissionError` touching the stamp is ignored (supports a folder warmed by another user); any `OSError` on creation, or a non-`PermissionError` `OSError` on reuse (such as a read-only filesystem), raises `RuntimeError("kelp: cannot write the generated driver into <folder> (<error>); set KELP_GENERATED_DIR to a writable folder")`.
    - Imports `path` as module `kelp_gen_drv_<fingerprint>` via `importlib.util.spec_from_file_location`. Reuses `sys.modules[name]` only when `Path(module.__file__).resolve() == path.resolve()` (building the same fingerprint in a second folder loads from that folder's path). Sets `sys.modules[name]` only after `exec_module` succeeds (popping it on any exception). On `FileNotFoundError` during import (e.g. a concurrent `clean_generated`), retries the create/stamp/import sequence once.
    - `build` **never removes a file**.
  - **Concurrent first start:** atomic `os.link` guarantees exactly one creator and identical bytes, but two processes compiling the same driver into a shared `NUMBA_CACHE_DIR` at the same time face the same concurrent-compile hazard as every other Numba kernel (`NRT_adapt_ndarray_to_python: 'descr' is NULL`). Keep the standard rule: **one `NUMBA_CACHE_DIR` per concurrent process, or pre-warm the cache**.
- **Cleanup (`clean_generated`) and orphan caches:**
  - Explicit only — nothing is removed automatically during `build`. Clean manually with `from kelp.backends.numba.driver_gen import clean_generated; clean_generated()`, or remove the generated folder when no run is starting.
  - `clean_generated(folder=None, *, older_than_days=CLEANUP_AGE_DAYS, keep=(), now=None) -> Tuple[Path, ...]` (`folder=None` uses `generated_dir()`; `keep` accepts a single fingerprint string or a sequence of fingerprints; `CLEANUP_AGE_DAYS = 30`).
  - Removes in `folder` only:
    - every `kelp_gen_drv_<32 hex>.py` not in `keep` whose last use — the newer `st_mtime` of the `.py` and its `.used` stamp — is older than `older_than_days` days, along with its `.used` stamp and `__pycache__/kelp_gen_drv_<fingerprint>.*` (Python bytecode and Numba's in-tree cache);
    - every `kelp_gen_drv_*.tmp` older than 1 day (`86400 s`).
  - Touches nothing else (no other filenames, no subfolders, nothing under `NUMBA_CACHE_DIR`); ignores `FileNotFoundError` and `PermissionError` on unlink.
  - **Orphan caches under `NUMBA_CACHE_DIR`:** when `NUMBA_CACHE_DIR` is set, Numba places compiled `.nbi`/`.nbc` files there rather than in `folder/__pycache__`, so removing a driver leaves orphan cache files in `NUMBA_CACHE_DIR` (harmless; wipe `NUMBA_CACHE_DIR` as usual — when `KELP_GENERATED_DIR` is not set, wiping `NUMBA_CACHE_DIR` also removes `kelp_generated/`, which is harmless because drivers are re-created on next build).
- **`SumDriver.__call__` validation:**
  - Raises `ValueError` naming the argument for: `out`, `active` (`bool`), or any array in `particle` (`float64`) not a 1-D C-contiguous `np.ndarray` of length `P = out.shape[0]`; missing or unknown particle array names; unknown scalar names (known `PER_CALL_SCALARS` read by no kernel are accepted and ignored); missing scalars read by a kernel; `seeds` of length other than `len(kernels)` or `None` when a kernel reads `seed` (`None` is accepted and passed as zeros when no kernel reads `seed`); `pid_offset`, any seed, or any `uint64` scalar not an integer in `[0, 2**64)` (`bool`/`np.bool_` refused); any `float64` scalar not a real number (`bool`/`np.bool_` refused).

## Optional JAX cross-backend test

- `tests/test_physics_conformance_jax.py` and `tests/_ops_jax.py` (`JAX_OPS`, `bind`, `with_ops`, `drag_terms`, `compare`) are **test-only**: KELP does not depend on JAX, and the module calls `pytest.importorskip("jax")` at import time (one skip when JAX is absent).
- Re-binds the unmodified Python sources of `tests/_physics_settling.py` and `tests/_physics_drag.py` to `JAX_OPS` under `jax.jit(jax.vmap(...))` on CPU (`JAX_PLATFORMS = "cpu"`, `jax_enable_x64 = True`) and compares them against generated Numba `SumDriver` instances over `P = 200,000` particles (10 % inactive) and `100,000` random 64-bit keys for draws.
- Because the two backends call different math libraries for `cbrt`, `pow`, `log`, and `cos`, the verdict combines a relative tolerance `|a − b| ≤ 1e-12 · Σ|terms|` with pinned lower bounds on the bit-identical share. Measured on CPU (JAX 0.12.1, Numba 0.65.1, NumPy 2.4.6):

| Output | Measured bit-identical share (active only) | Pinned lower bound | Largest `\|a − b\|` / term scale |
|---|---|---|---|
| `settling` | `0.9776` (`0.9752`) | `≥ 0.90` | `1.25e-13` |
| `drag` | `0.7195` (`0.6884`) | `≥ 0.60` | `5.02e-16` |
| three-kernel sum | `0.8285` (`0.8095`) | `≥ 0.70` | `2.45e-14` |
| `rng_hash`, `rng_uniform01`, `rng_uniform_pair` | `1.0` (100,000 keys) | `= 1.0` | `0` |
| `rng_normal` | `0.9079` (100,000 keys) | `≥ 0.85` | `2.42e-16` (scale: radius `sqrt(-2 log u1)`) |
