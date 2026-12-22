"""The generated driver of the ``post_step`` kernels (``kelp.backends.numba.hook_drivers``).

For each particle of a mask, every ``post_step`` kernel, in the given order,
returns a status proposal: status and reason as int8 codes and, for a kernel
with three outputs, the depth of the proposal, written only where the status
is not 0 (no change) and NaN elsewhere.  The inputs are pinned by value
(``post_input`` returns one integer input as its reason and one input as its
depth), the particle id is ``pid_offset + i``, the draws equal the Python
reference of ``kelp.api.ops`` bit for bit, and the driver file is named by the
fingerprint of the code in memory.

Each test names in its docstring the mutant that turns it red.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from kelp.api import KernelSpec, ops
from kelp.backends.numba.driver_gen import FILE_PREFIX, bind_kernel
from kelp.backends.numba.hook_drivers import (HookLayout, PostDriver, constant_key, layout_of,
                                              render_post_driver)
from tests import _physics_post as phys

HOOK = "post_step"
MODULE = 60
THREE = ("status", "reason", "z")
TWO = ("status", "reason")
SURFACED, SURFACE_HIT = 6, 3


@pytest.fixture(autouse=True)
def generated_folder(tmp_path_factory, monkeypatch):
    """Every test builds into its own folder of generated drivers."""
    folder = tmp_path_factory.mktemp("generated")
    monkeypatch.setenv("KELP_GENERATED_DIR", str(folder))
    return folder


def _kernel(fn, inputs, outputs=THREE, module_id=MODULE):
    return bind_kernel(KernelSpec(HOOK, fn, tuple(inputs), tuple(outputs)), module_id)


def _driver(kernels, folder, layout=None):
    return PostDriver(kernels, layout_of(kernels, HOOK) if layout is None else layout,
                      folder=folder)


def _codes(values):
    return np.ascontiguousarray(np.asarray(values, dtype=np.int8))


def _state(n, seed=3):
    """Per-particle inputs of ``n`` particles: distinct codes, depths and positions."""
    rng = np.random.default_rng(seed)
    return dict(status0=_codes(np.arange(n) % 9), reason0=_codes((np.arange(n) * 2 + 1) % 5),
                status=_codes((np.arange(n) * 7 + 1) % 9), reason=_codes((np.arange(n) * 3) % 5),
                z_bot=rng.uniform(10.0, 4000.0, n), z=rng.uniform(0.0, 4000.0, n),
                lon=rng.uniform(-180.0, 180.0, n), lat=rng.uniform(-80.0, 80.0, n),
                release_g=rng.integers(0, 12, n).astype(np.uint64))


_AUTO = object()


def _call(driver, state, mask, *, pid_offset=1000, g=12, real_id=5, t=3.1536e7, dt=600.0,
          time_dir=-1.0, z_top=0.5, seeds=_AUTO, consts=None):
    if seeds is _AUTO:
        seeds = ([2 ** 64 - 1 - 3 * k for k in range(len(driver.kernels))]
                 if any("seed" in k.spec.inputs for k in driver.kernels) else None)
    particle = {name: np.ascontiguousarray(state[name]) for name in driver.layout.particle}
    return driver(mask, status0=state["status0"], reason0=state["reason0"],
                  status=state["status"], reason=state["reason"], z_top=z_top,
                  z_bot=state["z_bot"], release_g=state["release_g"], pid_offset=pid_offset,
                  seeds=seeds, g=g, real_id=real_id, t=t, dt=dt, time_dir=time_dir,
                  consts=consts, particle=particle)


def test_render_is_deterministic_and_named(tmp_path):
    """The same kernels and layout render the same text twice; the text calls each kernel once,
    inside the mask; each kernel has its own three output arrays.  A driver of ``post_two`` then
    ``post_echo`` gives each kernel's proposal in its own place.

    Mutant: the kernels rendered in sorted order instead of the given order -> red (the
    outputs of the two kernels swapped)."""
    two = _kernel(phys.post_two, ("status0",), TWO)
    echo = _kernel(phys.post_echo, ("status0", "reason0", "z_bot"))
    kernels = [two, echo]
    layout = layout_of(kernels, HOOK)
    source = render_post_driver(kernels, layout)
    assert render_post_driver(kernels, layout) == source
    drive = source[source.index("def drive("):]
    assert drive.count("_k0(") == 1 and drive.count("_k1(") == 1
    for k in (0, 1):
        for name in ("out_status", "out_reason", "out_z"):
            assert f"{name}_{k}" in drive.splitlines()[0]
    assert drive.index("if mask[i]:") < drive.index("_k0(")
    assert render_post_driver([echo], layout_of([echo], HOOK)) != source
    state = _state(9)
    mask = np.ones(9, dtype=bool)
    out = _call(_driver(kernels, tmp_path), state, mask)
    surfaced = state["status0"] == SURFACED
    assert len(out) == 2
    np.testing.assert_array_equal(out[0][0], np.where(surfaced, 1, 0))
    np.testing.assert_array_equal(out[0][1], np.full(9, 3))
    assert np.isnan(out[0][2]).all()
    np.testing.assert_array_equal(out[1][1], state["reason0"])
    assert out[1][2][surfaced].tobytes() == state["z_bot"][surfaced].tobytes()


#: (code input, input) of each post_input kernel: every fixed input of the hook reaches a kernel
INPUT_PAIRS = (("status0", "t"), ("reason0", "age"), ("status", "dt"), ("reason", "time_dir"),
               ("status0", "z_top"), ("reason0", "z_bot"), ("status", "z"), ("reason", "lon"),
               ("status0", "lat"), ("reason0", "pid"), ("status", "release_g"), ("reason", "g"),
               ("status0", "seed"), ("reason0", "real_id"), ("status", "module_id"))


def test_inputs_reach_the_kernel(tmp_path):
    """``post_input`` bound to each fixed input: on 7 particles with distinct step-start and
    post-hook codes, ``pid_offset = 1000``, ``g = 12`` and a release step 0 (a release before
    the run's first step, clamped by the caller), every decoded input equals the given value
    bit for bit -- ``t``, ``age = (g - release_g)·dt``, ``dt``, ``time_dir``, ``z_top``,
    ``z_bot[i]``, ``z``, ``lon``, ``lat``, ``pid = pid_offset + i``, ``release_g``, ``g``, the
    kernel's ``seed``, ``real_id``, ``module_id`` and the four codes; the masked-out particle
    gets ``(0, 0, nan)`` from every kernel.

    Mutants of the template: ``status`` passed where ``status0`` is read -> red; ``pid`` without
    the offset -> red; ``age`` from ``g + 1`` -> red."""
    kernels = [_kernel(phys.post_input, pair, module_id=MODULE + k)
               for k, pair in enumerate(INPUT_PAIRS)]
    driver = _driver(kernels, tmp_path)
    assert driver.layout.particle == ("z", "lon", "lat")
    n = 7
    state = _state(n)
    state["release_g"][3] = 0
    assert len({bytes(state[c]) for c in ("status0", "reason0", "status", "reason")}) == 4
    mask = np.ones(n, dtype=bool)
    mask[4] = False
    seeds = [2 ** 64 - 1 - 3 * k for k in range(len(kernels))]
    out = _call(driver, state, mask, seeds=seeds)
    rel = state["release_g"].astype(np.float64)
    want = {"t": np.full(n, 3.1536e7), "age": (12.0 - rel) * 600.0, "dt": np.full(n, 600.0),
            "time_dir": np.full(n, -1.0), "z_top": np.full(n, 0.5), "z_bot": state["z_bot"],
            "z": state["z"], "lon": state["lon"], "lat": state["lat"],
            "pid": (1000 + np.arange(n)).astype(np.float64), "release_g": rel,
            "g": np.full(n, 12.0), "real_id": np.full(n, 5.0)}
    for k, (code, name) in enumerate(INPUT_PAIRS):
        status, reason, z = out[k]
        assert status.dtype == np.int8 and reason.dtype == np.int8 and z.dtype == np.float64
        if name == "seed":
            expected = np.full(n, np.float64(np.uint64(seeds[k])))
        elif name == "module_id":
            expected = np.full(n, float(MODULE + k))
        else:
            expected = want[name]
        assert z[mask].tobytes() == expected[mask].tobytes(), name
        assert reason[mask].tobytes() == state[code][mask].tobytes(), (code, name)
        np.testing.assert_array_equal(status[mask], 1)
        assert (status[4], reason[4]) == (0, 0) and math.isnan(z[4]), name


def test_no_change_leaves_no_depth(tmp_path):
    """``post_echo`` returns a depth for every particle but status 0 where the step-start status
    is not ``SURFACED``: the depth is NaN exactly there (and for the masked-out particles), the
    reason is the kernel's own everywhere in the mask.

    Mutant of the template: ``out_z_k[i] = z`` written unconditionally -> red."""
    driver = _driver([_kernel(phys.post_echo, ("status0", "reason0", "z_bot"))], tmp_path)
    n = 27
    state = _state(n)
    mask = np.arange(n) % 4 != 1
    ((status, reason, z),) = _call(driver, state, mask)
    fired = mask & (state["status0"] == SURFACED)
    assert fired.sum() >= 2 and (mask & ~fired).sum() >= 10
    np.testing.assert_array_equal(status, np.where(fired, 1, 0))
    np.testing.assert_array_equal(reason, np.where(mask, state["reason0"], 0))
    assert np.isnan(z[~fired]).all()
    assert z[fired].tobytes() == state["z_bot"][fired].tobytes()


def test_two_outputs(tmp_path):
    """``post_two`` has no depth output: ``z`` is NaN everywhere, also where the status fires;
    the reason is 3 in the mask and the status 1 where the step-start status is ``SURFACED``.

    Mutant of the template: the two-output kernel unpacked into three values -> red (the
    call fails: a typing error compiled, a ValueError in Python)."""
    driver = _driver([_kernel(phys.post_two, ("status0",), TWO)], tmp_path)
    n = 18
    state = _state(n)
    mask = np.ones(n, dtype=bool)
    ((status, reason, z),) = _call(driver, state, mask)
    surfaced = state["status0"] == SURFACED
    assert surfaced.sum() == 2
    np.testing.assert_array_equal(status, np.where(surfaced, 1, 0))
    np.testing.assert_array_equal(reason, 3)
    assert np.isnan(z).all() and z.dtype == np.float64


def test_draws_match_the_python_reference(tmp_path):
    """``post_draw`` on 64 particles (module id 32, so the key code ``comp_code(0, 1, 32)`` is
    65568): status and depth equal, element for element and bit for bit, the Python kernel
    evaluated per particle with Python ints and the draw written out here from ``kelp.api.ops``
    (stream 1, keyed by ``(seed, real_id, pid, g)``); a shard split at 23 gives the slices of
    the whole.

    Mutant of the test kernel: stream 0 in ``post_draw`` -> red (``u1`` differs from the
    written-out draw)."""
    module_id = 32
    assert ops.comp_code(0, 1, module_id) == 65568
    driver = _driver([_kernel(phys.post_draw, ("seed", "real_id", "pid", "g", "module_id"),
                              module_id=module_id)], tmp_path)
    n, seed, real_id, g, offset = 64, 12345, 2, 41, 500
    state = _state(n)
    mask = np.ones(n, dtype=bool)
    ((status, reason, z),) = _call(driver, state, mask, pid_offset=offset, g=g, real_id=real_id,
                                   seeds=[seed])
    with np.errstate(over="ignore"):
        python = [phys.post_draw(seed, real_id, offset + i, g, module_id) for i in range(n)]
    drawn = [ops.rng_uniform_pair(seed, real_id, offset + i, g, 65568) for i in range(n)]
    want_status = np.array([1 if u1 < 0.5 else 0 for u1, _ in drawn], dtype=np.int8)
    want_z = np.array([u1 + 1000.0 * u2 if u1 < 0.5 else math.nan for u1, u2 in drawn])
    np.testing.assert_array_equal(status, want_status)
    np.testing.assert_array_equal(status, np.array([p[0] for p in python], dtype=np.int8))
    np.testing.assert_array_equal(reason, 0)
    fired = status != 0
    assert 10 < fired.sum() < 54
    assert z[fired].tobytes() == want_z[fired].tobytes()
    assert z[fired].tobytes() == np.array([p[2] for p in python])[fired].tobytes()
    assert np.isnan(z[~fired]).all()
    k = 23
    parts = [_call(driver, {key: v[sl] for key, v in state.items()}, mask[sl],
                   pid_offset=offset + start, g=g, real_id=real_id, seeds=[seed])[0]
             for start, sl in ((0, slice(0, k)), (k, slice(k, None)))]
    for j, whole in enumerate((status, reason, z)):
        assert np.concatenate([p[j] for p in parts]).tobytes() == whole.tobytes()


def test_int8_cast_and_refusals(tmp_path):
    """The outputs are int8 arrays; a wrong dtype or length of a code array, a layout naming a
    fixed input of the hook (``status0``) or a seed column, and ``seeds`` missing while a kernel
    reads its seed or of the wrong length are refused with their messages; an empty kernel list
    and a kernel whose outputs are not ``(status, reason[, z], <writes>...)`` (each write once)
    too, and a write the layout's written properties do not list.

    Mutants: the reserved-name check skipped for the ``post_step`` hook -> red; the seed-column
    rule kept for the column hook only -> red."""
    draw = _kernel(phys.post_draw, ("seed", "real_id", "pid", "g", "module_id"))
    driver = _driver([draw], tmp_path)
    state = _state(5)
    mask = np.ones(5, dtype=bool)
    ((status, reason, _),) = _call(driver, state, mask, seeds=[7])
    assert status.dtype == np.int8 and reason.dtype == np.int8
    for name, bad, message in (
            ("status0", state["status0"].astype(np.int32),
             "kelp: status0 must be a 1-D int8 array, got a int32 array of 1 dimensions"),
            ("reason", state["reason"][:4].copy(),
             "kelp: reason has length 4, the particle count (len(out)) is 5"),
            ("z_bot", state["z_bot"].astype(np.float32),
             "kelp: z_bot must be a 1-D float64 array, got a float32 array of 1 dimensions"),
            ("release_g", state["release_g"].astype(np.int64),
             "kelp: release_g must be a 1-D uint64 array, got a int64 array of 1 dimensions")):
        wrong = dict(state)
        wrong[name] = bad
        with pytest.raises(ValueError) as exc:
            _call(driver, wrong, mask, seeds=[7])
        assert str(exc.value) == message
    with pytest.raises(ValueError) as exc:
        _call(driver, state, mask, seeds=None)
    assert str(exc.value) == "kelp: seeds: missing; a kernel reads its seed, give one per kernel (1)"
    with pytest.raises(ValueError) as exc:
        _call(driver, state, mask, seeds=[7, 8])
    assert str(exc.value) == "kelp: seeds: 2 given, one per kernel (1) needed"
    echo = _kernel(phys.post_echo, ("status0", "reason0", "x_a"))
    with pytest.raises(ValueError, match="'status0' is a fixed input of the hook post_step"):
        render_post_driver([echo], HookLayout(particle=("x_a", "status0"), constants=()))
    with pytest.raises(ValueError) as exc:
        render_post_driver([echo], HookLayout(particle=("x_a", "seed_column_7"), constants=()))
    assert str(exc.value) == ("kelp: the particle array 'seed_column_7' is not an input of the "
                              "hook post_step")
    with pytest.raises(ValueError, match="no post_step kernel"):
        PostDriver((), HookLayout(particle=(), constants=()), folder=tmp_path)
    for outputs in (("z",), ("status", "reason", "x", "z"), ("reason", "status"),
                    ("status", "reason", "x", "x")):
        bad = _kernel(phys.post_two, ("status0",), outputs)
        with pytest.raises(ValueError) as exc:
            render_post_driver([bad], HookLayout(particle=(), constants=()))
        assert str(exc.value) == (
            "kelp: kernel tests._physics_post.post_two: a post_step kernel has the outputs "
            f"(status, reason[, z], <writes>...), each write once, got {outputs!r}")
    # a property write the layout does not list
    bad = _kernel(phys.post_two, ("status0",), ("status", "reason", "z", "x"))
    with pytest.raises(ValueError) as exc:
        render_post_driver([bad], HookLayout(particle=(), constants=()))
    assert str(exc.value) == ("kelp: the layout's written properties () are not the properties "
                              "the kernels write, in output order: ('x',)")


def test_layout_and_constants(tmp_path):
    """``layout_of`` gives the post_step hook's arrays (``z``, ``lon``, ``lat`` and properties)
    and constants in the order first read; the codes and the scalars are not layout arrays; a
    constant reaches the kernel of its module.

    Mutant: ``layout_of`` refusing the ``post_step`` hook -> red."""
    kernels = [_kernel(phys.post_echo, ("status0", "reason", "x_a")),
               _kernel(phys.post_echo, ("status", "reason0", "const.depth")),
               _kernel(phys.post_input, ("status0", "lon"))]
    layout = layout_of(kernels, HOOK)
    assert layout == HookLayout(particle=("x_a", "lon"),
                                constants=(constant_key(MODULE, "depth"),))
    driver = _driver(kernels, tmp_path)
    n = 9
    state = _state(n)
    state["x_a"] = np.linspace(1.0, 9.0, n)
    out = _call(driver, state, np.ones(n, dtype=bool), consts=np.array([2.5]))
    fired = state["status0"] == SURFACED
    assert out[0][2][fired].tobytes() == state["x_a"][fired].tobytes()
    fired = state["status"] == SURFACED
    np.testing.assert_array_equal(out[1][2][fired], 2.5)
    assert out[2][2].tobytes() == state["lon"].tobytes()


def test_fingerprint_and_folder(tmp_path, monkeypatch):
    """The driver file lands in the given folder, named by its fingerprint; a second build of
    the same kernels reuses it (``created`` False); the kernel's code changed in memory changes
    the name (and the draws), and the old code gives the old name again.

    Mutant: the post driver built under a fixed name instead of the fingerprint of the walk ->
    red (the name does not change with the code)."""
    folder = tmp_path / "drivers"
    kernels = [_kernel(phys.post_draw, ("seed", "real_id", "pid", "g", "module_id"))]
    first = _driver(kernels, folder)
    assert first.created and first.path.parent == folder
    assert first.path.name == f"{FILE_PREFIX}{first.fingerprint}.py"
    again = _driver(kernels, folder)
    assert not again.created and again.path == first.path
    namespace = {}
    exec(compile("def post_draw(seed, real_id, pid, g, module_id):\n"
                 "    u1, u2 = ops.rng_uniform_pair(seed, real_id, pid, g, "
                 "ops.comp_code(0, 2, module_id))\n"
                 "    return (ops.select(u1 < 0.5, 1, 0), 0, u1 + 1000.0 * u2)\n",
                 "<changed>", "exec"), namespace)
    with monkeypatch.context() as m:
        m.setattr(phys.post_draw, "__code__", namespace["post_draw"].__code__)
        changed = _driver(kernels, folder)
        assert changed.created and changed.fingerprint != first.fingerprint
        assert changed.path.parent == folder and changed.path != first.path
    assert _driver(kernels, folder).fingerprint == first.fingerprint


def test_output_tuples_agree_with_the_registry():
    """The backend keeps its own copy of the allowed output tuples (it may not
    import the engine); both copies must say the same. Mutant: a tuple added
    to one copy only."""
    from kelp.backends.numba import hook_drivers
    from kelp.engine import registry
    assert tuple(hook_drivers._POST_OUTPUTS) == tuple(registry.POST_STEP_OUTPUTS)
