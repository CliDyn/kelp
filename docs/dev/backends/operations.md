# Developer notes — scalar operations

> **Covers:** `api/ops.py`, its Numba implementation, the bit contract, the test against JAX.
> **Index:** [backends.md](../backends.md).
> **Code:** `src/kelp/api/ops.py:select`, `src/kelp/api/ops.py:fori_loop`, `src/kelp/api/ops.py:rint`, `src/kelp/api/ops.py:rng_normal`, `src/kelp/backends/numba/ops_numba.py:register_physics_modules`, `src/kelp/backends/numba/ops_numba.py:forget_compiled_physics`.

## Scalar operations (`api/ops.py`)

- **Submodule and imports:** `kelp.api.ops` is not re-exported from `kelp.api`; module code imports it as `from kelp.api import ops` (or `import kelp.api.ops as ops`). It imports only the standard library (`math`, `typing`) and never loads `kelp.backends`.
- **Exports (`__all__`):**
  - `MATH_NAMES` (23, in order): `select`, `abs`, `sqrt`, `cbrt`, `exp`, `log`, `log10`, `pow`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan2`, `tanh`, `erfc`, `floor`, `minimum`, `maximum`, `clip`, `isfinite`, `fori_loop`, `rint`.
  - `RNG_NAMES` (5, in order): `comp_code`, `rng_hash`, `rng_uniform01`, `rng_uniform_pair`, `rng_normal`.
  - `KERNEL_NAMES = MATH_NAMES + RNG_NAMES` (28 names: everything a kernel may call as `ops.<name>`).
- **Signatures:**
  - Unary math `f(x)`: `abs`, `sqrt`, `cbrt`, `exp`, `log`, `log10`, `sin`, `cos`, `tan`, `asin`, `acos`, `tanh`, `erfc`, `floor`, `rint`, `isfinite(x) -> bool`.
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
  - `rint(x)` returns the nearest integral value as a `float`, a tie going to the even one; the sign of `x` is kept on a zero result and `±inf` and `NaN` pass through (compiled: `np.rint(np.float64(x))`, the same bits).
  - `fori_loop` runs `for i in range(lower, upper): carry = body(i, carry)` and returns `carry`.
  - **Domain-error rule:** where a formula is not defined (`log(0.0)`, `sqrt(-1.0)`, `exp(1000.0)`, `pow(-8.0, 1/3)`, `sin(inf)`, division by zero), the Python reference raises (`ValueError`, `OverflowError`, `ZeroDivisionError`), while compiled Numba code returns `NaN` or `±inf` (and raises the same exception type under `NUMBA_DISABLE_JIT=1`). This makes an unguarded branch of `ops.select` fail loudly in Python.
  - **Draws:** `comp_code` masks each argument with `int(x) & (2**64 - 1)` and returns `((s << 32) | (t << 16) | m) & (2**64 - 1)` as a Python `int` without range checks (matching the compiled `kelp.api.comp_code`; `kelp.numerics.rng.comp_code_py` is the checked form). `rng_hash` masks all five keys to 64 bits and runs the keyed SplitMix64 chain (`_SM_GAMMA`, `_SM_MIX1`, `_SM_MIX2`, matching `numerics/diffusion.py:_philox_uint64`). `rng_uniform01` computes `float(h >> 11) * 2**-53` in `[0, 1)`. `rng_uniform_pair` computes `(float((h >> 32) & 0xFFFFFFFF) * 2**-32 + 2**-33, float(h & 0xFFFFFFFF) * 2**-32 + 2**-33)` in `(0, 1)`, high 32 bits first. `rng_normal` computes Box-Muller `math.sqrt(-2.0 * math.log(u1)) * math.cos((2.0 * math.pi) * u2)`.


## Numba implementations (`backends/numba/ops_numba.py`)

- **Import timing and boundaries:** `kelp.backends` (`backends/__init__.py`, `backends/numba/__init__.py`) is imported only by itself and lazily (inside functions) by `kelp.engine.preflight`, `kelp.engine.column` and, for a step with velocity terms, `kelp.numerics.integrators._run_generic`. `import kelp`, `import kelp.api`, `import kelp.api.ops`, `import kelp.engine.registry`, and any run or `kelp info` without module kernels and without a running vertical column step (no modules, properties-only modules, or a 3-D outcome module without kernels and without the `A_z` kick) never load `kelp.backends` (pinned statically and in a fresh interpreter by `tests/test_import_boundaries.py` and `tests/test_api_surface.py::test_ops_import_is_light`). `kelp.tracking` and `kelp.cli.main` never import `kelp.backends`. From `kelp`, `ops_numba.py` imports only `kelp.api.ops` and `kelp.numerics.diffusion`.
- **Registrations and fixed fingerprint roots:** importing `ops_numba` registers one Numba `overload` per name of `ops.KERNEL_NAMES`, recording each name in `OVERLOADED: FrozenSet[str]` (`== frozenset(ops.KERNEL_NAMES)`) and its typing function in `_OVERLOADS: Dict[str, Callable]`. `UNFUSED: Tuple[str, ...] = ("sin", "cos", "pow")`. Two accessors expose the fixed roots for the fingerprint walk:
  - `fingerprint_roots() -> Tuple[Callable, ...]`: the typing functions in `_OVERLOADS` sorted by name, walked fully (needed because `_math_unary` registers overloads through module-level code that no function names);
  - `fingerprint_code_roots() -> Tuple[Callable, ...]`: `(_overload, register_physics_modules)`, entered into the fingerprint as code records only (their globals hold the mutable registries `_overloaded`, `_OVERLOADS`, and `_REGISTERED`, which grow within a process and are not accepted by the value walker).
- **Bit contract** ("bitwise" = equal `uint64` views of the `float64` results, or both `NaN` with payload/sign unspecified; `-0.0` and `+0.0` distinct unless stated; pinned by `tests/test_api_ops.py`):

| Name | Compiled form (`ops_numba.py`) | Contract against the Python body / core |
|---|---|---|
| `select` | `a if cond else b` | bitwise |
| `abs` | `abs(x)`; of an integer or a boolean `abs(np.float64(x))` | bitwise; an integer or boolean argument gives a float, as the Python body does, exact for `-2**63`, and `abs(x > 0.0) + abs(x > -1.0)` is `2.0` with the JIT on and off (`test_abs_of_an_integer_is_a_float`) |
| `sqrt`, `exp`, `log`, `log10`, `tan`, `asin`, `acos`, `atan2`, `tanh`, `erfc`, `isfinite` | `math.<name>(np.float64(x))` lowering (arguments widened first, so a float32 argument is computed in double precision as in the body) | bitwise wherever the Python body returns (`isfinite` as `bool`), for float64, float32 and integer arguments (`test_float32_and_integer_arguments_follow_the_body`); where Python raises a domain error, `NaN` or `±inf` (same exception type under `NUMBA_DISABLE_JIT=1`) |
| `cbrt` | external libm `cbrt` via Numba `intrinsic` `_libm_cbrt` (argument cast to double) | bitwise for every float, negatives included |
| `sin`, `cos`, `pow` | libm via private `noinline` `optnone` LLVM wrappers (`_unfused_sin`, `_unfused_cos`, `_unfused_pow`) | bitwise wherever Python returns; `sin` and `cos` of one argument are never merged into `sincos`; `pow` with constant operands is never rewritten |
| `floor` | `np.floor(np.float64(x))` | bitwise, signed zeros and `±inf`/`NaN` included; an integer argument gives a float, as the Python body does (`test_floor_of_an_integer_is_a_float`) |
| `rint` | `np.rint(np.float64(x))` (`_ol_rint`) | bitwise, ties to even, signed zeros and `±inf`/`NaN` preserved; integer arguments return `float` (adding `_ol_rint` to `fingerprint_roots()` causes a one-time driver filename/fingerprint change across all generated drivers while existing driver sources stay unchanged) |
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
- **`forget_compiled_physics() -> None`:**
  - Drops Numba's in-process compiled forms of every function in `_REGISTERED` and of every `ops.<name>` overload in `sorted(_OVERLOADS)` (28 overloads, including `ops.fori_loop`, which caches one compiled form per loop body).
  - Under `NUMBA_DISABLE_JIT=1` it returns immediately without touching Numba's typing context.
  - Otherwise, under `numba.core.compiler_lock.global_compiler_lock`, it calls `cpu_target.typing_context.refresh()` and clears `_impl_cache` on every template of each target function. If a function type has no `templates` or a template has no `_impl_cache` dictionary, it raises `RuntimeError` naming the Numba version and missing attribute.
  - Already-compiled drivers keep their compiled code; the next compile of a driver compiles the physics callees and `ops` overloads afresh from their current in-memory code and values. Cost on a login node: the reset call itself takes ~0.18 ms; compiling a second driver after the reset in a warm process adds ~0.35–0.85 s (~0.35 s for the registered physics callees plus ~0.5 s for the `ops` overloads).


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
