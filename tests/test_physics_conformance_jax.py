"""The test physics kernels under ``jax.vmap`` against the generated Numba driver.

Optional: the module is skipped (one skip) where JAX is not installed; JAX is
not a dependency of KELP.  The same Python sources of
``tests._physics_settling`` and ``tests._physics_drag`` run twice: compiled
by Numba through the generated summed driver
(``kelp.backends.numba.driver_gen.SumDriver``), and re-bound to the JAX ops
table of ``tests._ops_jax`` under ``jax.jit(jax.vmap(...))`` on the CPU with
64-bit floats.

The two backends use different implementations of ``cbrt``, ``pow``,
``log``, ``cos``, so the results are not bit for bit equal.  The verdict per
output is ``|a - b| <= 1e-12 * sum|terms|`` (the terms of a kernel: for the
drag kernel the deterministic velocity and the noise, for the three-kernel
sum the four terms of its three kernels), plus a pinned lower bound of the
share of bit-identical results.  The draws are integer arithmetic (the hash)
or exact float arithmetic (the uniforms) and must agree bit for bit; the
normal draw goes through ``log`` and ``cos``.

Mutants (``test_conformance_mutants``): ``select_swapped`` (the JAX
``select`` with its branches swapped) breaks the tolerance;
``cbrt_pow`` (``cbrt`` as ``sign(x) * |x| ** (1/3)``) stays inside the
tolerance but lowers the bit-identical share of the settling kernel below
its pin.
"""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("JAX_PLATFORMS", "cpu")
jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from kelp.api import ops  # noqa: E402
from tests import _ops_jax as J  # noqa: E402
from tests import _physics_cases as C  # noqa: E402
from tests import _physics_drag as drag_module  # noqa: E402
from tests import _physics_settling as settling_module  # noqa: E402

P = 200_000
PID_OFFSET = 1000
N_DRAWS = 100_000
#: module ids of the three kernels of ``tests._physics_cases.three_kernels``
SETTLING_ID, DRAG_ID, SMALL_ID = 33, 34, 35

#: pinned lower bounds of the bit-identical shares (measured values in the docs)
SHARE_SETTLING = 0.90
SHARE_DRAG = 0.60
SHARE_SUM = 0.70
SHARE_NORMAL = 0.85


@pytest.fixture(scope="module", autouse=True)
def generated_folder(tmp_path_factory):
    """Every generated driver of this module goes to a temporary folder."""
    folder = tmp_path_factory.mktemp("generated_jax")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KELP_GENERATED_DIR", str(folder))
        yield folder


@pytest.fixture(scope="module")
def data():
    return C.inputs(P)


@pytest.fixture(scope="module")
def numba_outputs(generated_folder, data):
    """settling(d_eq), drag(d_eq) and the three-kernel sum from generated drivers."""
    from kelp.backends.numba.driver_gen import SumDriver, SumLayout

    kernels, layout = C.three_kernels()
    arrays = C.particle_arrays(data)
    out = {}
    for name, ks, seeds in (("settling", [kernels[0]], (C.SEEDS[0],)),
                            ("drag", [kernels[1]], (C.SEEDS[1],)),
                            ("sum", kernels, C.SEEDS)):
        driver = SumDriver(ks, SumLayout(particle=layout.particle))
        assert driver.path.parent == generated_folder.resolve()
        res = np.empty(P)
        driver(data["active"], arrays, res, pid_offset=PID_OFFSET, scalars=C.SCALARS, seeds=seeds)
        out[name] = res
    return out


def _jax_inputs(data):
    j = {name: jnp.asarray(data[name]) for name in C.PARTICLE}
    j["active"] = jnp.asarray(data["active"])
    j["pid"] = jnp.asarray(np.uint64(PID_OFFSET) + np.arange(P, dtype=np.uint64))
    return j


_DRAG_AXES = (0, 0, 0, 0, 0, None, None, 0, None, None)


def _drag_scalars():
    return (np.uint64(C.SEEDS[1]), np.uint64(C.SCALARS["real_id"]))


def jax_outputs(data, table=None):
    """settling, drag and the three-kernel sum with the kernels bound to ``table``."""
    settling = jax.jit(jax.vmap(J.bind(settling_module, table).settling_velocity))
    drag = jax.jit(jax.vmap(J.bind(drag_module, table).drag_velocity, in_axes=_DRAG_AXES))
    j = _jax_inputs(data)
    seed, real_id = _drag_scalars()
    k0 = settling(j["d_eq"], j["rho_p"], j["rho_w"], j["nu_w"])
    k1 = drag(j["d_eq"], j["rho_p"], j["rho_w"], j["nu_w"], j["sigma_w"], seed, real_id, j["pid"],
              np.uint64(C.SCALARS["g"]), np.uint64(DRAG_ID))
    k2 = settling(j["d_small"], j["rho_p"], j["rho_w"], j["nu_w"])
    act = j["active"]
    acc = k0 + k1
    acc = acc + k2
    return {"settling": np.asarray(jnp.where(act, k0, 0.0)),
            "drag": np.asarray(jnp.where(act, k1, 0.0)),
            "sum": np.asarray(jnp.where(act, acc, 0.0))}


@pytest.fixture(scope="module")
def jax_true(data):
    return jax_outputs(data)


def term_scales(data):
    """The term scales of each output, from the kernels bound to the true JAX table."""
    settling = jax.jit(jax.vmap(J.bind(settling_module).settling_velocity))
    terms = jax.jit(jax.vmap(lambda *a: J.drag_terms(drag_module, *a), in_axes=_DRAG_AXES))
    j = _jax_inputs(data)
    seed, real_id = _drag_scalars()
    k0 = np.abs(np.asarray(settling(j["d_eq"], j["rho_p"], j["rho_w"], j["nu_w"])))
    w_det, noise = terms(j["d_eq"], j["rho_p"], j["rho_w"], j["nu_w"], j["sigma_w"], seed, real_id,
                         j["pid"], np.uint64(C.SCALARS["g"]), np.uint64(DRAG_ID))
    drag = np.abs(np.asarray(w_det)) + np.abs(np.asarray(noise))
    k2 = np.abs(np.asarray(settling(j["d_small"], j["rho_p"], j["rho_w"], j["nu_w"])))
    act = data["active"]
    return {"settling": np.where(act, k0, 0.0), "drag": np.where(act, drag, 0.0),
            "sum": np.where(act, k0 + drag + k2, 0.0)}


@pytest.fixture(scope="module")
def scales(data):
    return term_scales(data)


def _verdicts(numba_outputs, jax_out, scales):
    return {name: J.compare(numba_outputs[name], jax_out[name], scales[name])
            for name in ("settling", "drag", "sum")}


PINS = {"settling": SHARE_SETTLING, "drag": SHARE_DRAG, "sum": SHARE_SUM}


def _check(result, pin, name):
    assert result["within_tolerance"], (
        f"{name}: |numba - jax| exceeds 1e-12 * term scale: {result}")
    assert result["share"] >= pin, f"{name}: bit-identical share below {pin}: {result}"


def test_jax_ops_cover_the_kernel_names():
    """The JAX table has exactly the names a kernel may call.

    Mutant: a name of ``ops.KERNEL_NAMES`` missing from ``JAX_OPS`` → red."""
    assert set(vars(J.JAX_OPS)) == set(ops.KERNEL_NAMES)


def test_settling_conforms(numba_outputs, jax_true, scales):
    """Settling kernel: within 1e-12 of its value, bit-identical share >= 0.90.

    Mutant: ``cbrt_pow`` (``test_conformance_mutants``) → the share falls."""
    _check(J.compare(numba_outputs["settling"], jax_true["settling"], scales["settling"]),
           SHARE_SETTLING, "settling")


def test_drag_conforms(numba_outputs, jax_true, scales):
    """Drag kernel (Newton, a tuple-carry loop, a normal draw): within 1e-12 of
    ``|w_det| + |noise|``, share >= 0.60.

    Mutant: ``select_swapped`` → the tolerance fails."""
    _check(J.compare(numba_outputs["drag"], jax_true["drag"], scales["drag"]), SHARE_DRAG, "drag")


def test_sum_conforms(numba_outputs, jax_true, scales):
    """The generated three-kernel driver against the JAX sum in the same order:
    within 1e-12 of ``|k0| + |w_det| + |noise| + |k2|``, share >= 0.70.

    Mutant: ``select_swapped`` → the tolerance fails."""
    _check(J.compare(numba_outputs["sum"], jax_true["sum"], scales["sum"]), SHARE_SUM, "sum")


def test_draws_conform():
    """The JAX draws against the Python reference bodies of ``kelp.api.ops``
    (equal to the compiled draws) on random 64-bit keys: the hash and both
    uniforms bit for bit; the normal draw within 1e-12 of its radius
    ``sqrt(-2 log u1)``, share >= 0.85.

    Mutant: ``rng_uniform_pair`` with its two halves swapped in ``_ops_jax``
    → the uniform pair and the normal draw red."""
    keys = np.random.default_rng(7).integers(0, 2**64, size=(N_DRAWS, 5), dtype=np.uint64,
                                             endpoint=False)
    rows = [tuple(int(k) for k in row) for row in keys]
    cols = [jnp.asarray(keys[:, c]) for c in range(5)]

    h_ref = np.array([ops.rng_hash(*r) for r in rows], dtype=np.uint64)
    h_jax = np.asarray(jax.jit(jax.vmap(J.rng_hash))(*cols))
    assert h_jax.dtype == np.uint64
    assert np.array_equal(h_ref, h_jax), f"rng_hash: {int(np.sum(h_ref != h_jax))} differences"

    u_ref = np.array([ops.rng_uniform01(*r) for r in rows])
    u_jax = np.asarray(jax.jit(jax.vmap(J.rng_uniform01))(*cols))
    res = J.compare(u_ref, u_jax, np.abs(u_ref))
    assert res["share"] == 1.0, f"rng_uniform01: {res}"

    pair_ref = np.array([ops.rng_uniform_pair(*r) for r in rows])
    p1, p2 = jax.jit(jax.vmap(J.rng_uniform_pair))(*cols)
    for c, got in enumerate((p1, p2)):
        res = J.compare(pair_ref[:, c], np.asarray(got), pair_ref[:, c])
        assert res["share"] == 1.0, f"rng_uniform_pair[{c}]: {res}"

    n_ref = np.array([ops.rng_normal(*r) for r in rows])
    n_jax = np.asarray(jax.jit(jax.vmap(J.rng_normal))(*cols))
    radius = np.sqrt(-2.0 * np.log(pair_ref[:, 0]))
    _check(J.compare(n_ref, n_jax, radius), SHARE_NORMAL, "rng_normal")


MUTANTS = {
    "select_swapped": dict(select=lambda c, a, b: jnp.where(c, b, a)),
    "cbrt_pow": dict(cbrt=lambda x: jnp.sign(x) * jnp.abs(x) ** (1.0 / 3.0)),
}


@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_conformance_mutants(mutant, numba_outputs, scales, data):
    """Each mutant of the JAX table fails the verdict, by its mechanism.

    ``select_swapped``: the tolerance fails on the settling kernel.
    ``cbrt_pow``: every output stays within the tolerance, but the settling
    kernel's bit-identical share falls below its pin."""
    got = _verdicts(numba_outputs, jax_outputs(data, J.with_ops(**MUTANTS[mutant])), scales)
    passed = {name: r["within_tolerance"] and r["share"] >= PINS[name] for name, r in got.items()}
    assert not all(passed.values()), f"{mutant}: the verdict did not fail: {got}"
    if mutant == "select_swapped":
        assert not got["settling"]["within_tolerance"], got["settling"]
    else:
        assert all(r["within_tolerance"] for r in got.values()), got
        assert got["settling"]["share"] < SHARE_SETTLING, got["settling"]
