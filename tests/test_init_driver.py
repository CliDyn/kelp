"""The generated driver of the ``init_particles`` kernels (``kelp.backends.numba.hook_drivers``).

For each particle of a mask, every init kernel, in the given order, writes its
one output property at ``i``.  The inputs are pinned by value (``ColumnEcho``
copies each into a property), the particle id is ``pid_offset + i`` so a shard
of the particles gives the slice of the whole, threads and the compiled code do
not change a bit, and a drawing kernel keyed by the release step gives the
lognormal speeds of a settling-velocity spectrum at release.

Each test names in its docstring the mutant that turns it red.
"""
from __future__ import annotations

import math

import numba
import numpy as np
import pytest

from kelp.api import KernelSpec, ops
from kelp.backends.numba.driver_gen import bind_kernel
from kelp.backends.numba.hook_drivers import (HookLayout, InitDriver, constant_key, layout_of,
                                              render_init_driver)
from tests import _physics_column as phys
from tests._module_column import ECHO_FLOAT_INPUTS, ECHO_UINT_INPUTS, ColumnEcho, Sinker

THREADS = min(4, numba.config.NUMBA_NUM_THREADS)
SENTINEL = -7.25
ECHO = ColumnEcho.module_id


@pytest.fixture(autouse=True)
def generated_folder(tmp_path_factory, monkeypatch):
    """Every test builds into its own folder of generated drivers."""
    folder = tmp_path_factory.mktemp("generated")
    monkeypatch.setenv("KELP_GENERATED_DIR", str(folder))
    return folder


def _echo_kernels():
    """ColumnEcho's init kernels, then ``w_col`` from a constant and a copy of it (a later
    kernel reading an earlier kernel's output)."""
    module = ColumnEcho.parse_config({"seed_column": 9, "value": 0.25})
    kernels = [bind_kernel(k, ECHO) for k in module.kernels() if k.hook == "init_particles"]
    kernels.append(bind_kernel(KernelSpec("init_particles", phys.init_w, ("const.w",), ("w_col",)),
                               Sinker.module_id))
    kernels.append(bind_kernel(KernelSpec("init_particles", phys.echo_float, ("w_col",),
                                          ("w_copy",)), Sinker.module_id))
    return kernels


@pytest.fixture(scope="module")
def echo(tmp_path_factory):
    folder = tmp_path_factory.mktemp("generated_echo")
    kernels = _echo_kernels()
    return InitDriver(kernels, layout_of(kernels, "init_particles"), folder=folder)


def _inputs(n, seed=4):
    rng = np.random.default_rng(seed)
    return dict(mask=rng.uniform(0.0, 1.0, n) > 0.3,
                release_g=rng.integers(0, 60, n).astype(np.uint64),
                z=rng.uniform(0.0, 4000.0, n), lon=rng.uniform(-180.0, 180.0, n),
                lat=rng.uniform(-80.0, 80.0, n), seed_column_9=rng.normal(0.0, 1.0, n))




def _call(driver, inp, *, sl=slice(None), pid_offset=1000, g=73, t=3.1536e7, dt=600.0,
          time_dir=-1.0, real_id=5, drive=None):
    n = inp["mask"][sl].shape[0]
    out = {name: np.full(n, SENTINEL) for name in driver.outputs}
    consts = {constant_key(ECHO, "value"): 0.25, constant_key(Sinker.module_id, "w"): 2.5e-3}
    seeds = [2 ** 64 - 1 - 3 * k for k in range(len(driver.kernels))]
    particle = {name: np.ascontiguousarray(inp[name][sl]) for name in driver.layout.particle}
    with pytest.MonkeyPatch.context() as mp:
        if drive is not None:
            mp.setattr(driver, "drive", drive)
        driver(np.ascontiguousarray(inp["mask"][sl]), pid_offset=pid_offset,
               release_g=np.ascontiguousarray(inp["release_g"][sl]), g=g, real_id=real_id, t=t,
               dt=dt, time_dir=time_dir, seeds=seeds,
               consts=np.array([consts[k] for k in driver.layout.constants]), particle=particle,
               out=out)
    return out, seeds


def _bytes(out):
    return {k: v.tobytes() for k, v in out.items()}


def test_init_driver(echo):
    """Each echo kernel writes its input: ``t``, ``age = (g - release_g)·dt``, ``dt``,
    ``time_dir``, ``z``, ``lon``, ``lat``, ``pid = pid_offset + i``, ``release_g``, ``g``, its
    ``seed``, ``real_id``, ``module_id``, a seed column, a constant; a later kernel reads an
    earlier kernel's output; only masked particles are written; the shards of the particles
    (``pid_offset + k``) give the slices of the whole; 1 thread = several; compiled = Python.

    Mutants of the template: ``pid = i`` without ``pid_offset`` -> red (the shard slices);
    the kernels called in reverse order -> red (``w_copy`` reads the old ``w_col``)."""
    n = 1200
    inp = _inputs(n)
    out, seeds = _call(echo, inp)
    m = inp["mask"]
    rel = inp["release_g"]
    names = [k.spec.outputs[0] for k in echo.kernels]
    want = {"echo_t": np.full(n, 3.1536e7), "echo_age": (73.0 - rel.astype(np.float64)) * 600.0,
            "echo_dt": np.full(n, 600.0), "echo_time_dir": np.full(n, -1.0),
            "echo_z": inp["z"], "echo_lon": inp["lon"], "echo_lat": inp["lat"],
            "echo_pid": (1000 + np.arange(n)).astype(np.float64),
            "echo_release_g": rel.astype(np.float64), "echo_g": np.full(n, 73.0),
            "echo_seed": np.full(n, np.float64(np.uint64(seeds[names.index("echo_seed")]))),
            "echo_real_id": np.full(n, 5.0), "echo_module_id": np.full(n, float(ECHO)),
            "echo_seed_column": inp["seed_column_9"], "echo_const": np.full(n, 0.25),
            "w_col": np.full(n, 2.5e-3), "w_copy": np.full(n, 2.5e-3)}
    assert set(want) == set(echo.outputs) == {f"echo_{x}" for x in ECHO_FLOAT_INPUTS
                                              + ECHO_UINT_INPUTS + ("seed_column", "const")} \
        | {"w_col", "w_copy"}
    for name, values in want.items():
        assert out[name][m].tobytes() == values[m].tobytes(), name
        assert np.all(out[name][~m] == SENTINEL), name

    k = 377
    first, _ = _call(echo, inp, sl=slice(0, k), pid_offset=1000)
    second, _ = _call(echo, inp, sl=slice(k, None), pid_offset=1000 + k)
    for name in echo.outputs:
        assert np.concatenate([first[name], second[name]]).tobytes() == out[name].tobytes(), name

    previous = numba.get_num_threads()
    try:
        for threads in sorted({1, THREADS}):
            numba.set_num_threads(threads)
            assert _bytes(_call(echo, inp)[0]) == _bytes(out)
    finally:
        numba.set_num_threads(previous)
    python = getattr(echo.drive, "py_func", echo.drive)
    assert _bytes(_call(echo, inp, drive=python)[0]) == _bytes(out)


def test_init_layout_refusals():
    """The layout names what the template cannot take.

    Mutant: the check of a layout array that an init kernel writes removed -> red."""
    kernels = _echo_kernels()
    layout = layout_of(kernels, "init_particles")
    assert "w_col" not in layout.particle
    assert layout.particle == ("z", "lon", "lat", "seed_column_9")
    with pytest.raises(ValueError, match="written by an init kernel"):
        render_init_driver(kernels, HookLayout(particle=layout.particle + ("w_col",),
                                               constants=layout.constants))
    with pytest.raises(ValueError, match="more than once"):
        render_init_driver(kernels + kernels[-1:], layout)
    with pytest.raises(ValueError, match="is a fixed input of the hook"):
        render_init_driver(kernels, HookLayout(particle=("pid",), constants=()))
    with pytest.raises(ValueError, match="no init kernel"):
        InitDriver((), HookLayout(particle=(), constants=()))


# ---------------------------------------------------------------------------
# A drawing init kernel: settling speeds at release
# ---------------------------------------------------------------------------

DAY = 86400.0
#: w·86400 of the first three particles: seed 12345, realization 0, release steps 32, 39, -2
LOGNORMAL_W_DAY = (54.792883825, 74.183965147, 80.719829707)
#: the 53-bit uniform of particle 0, step 0, component 32
UNIFORM_PID0 = 0.422548966651052


def _draw_driver(fn, inputs, folder):
    kernel = bind_kernel(KernelSpec("init_particles", fn, inputs, ("w_col",)), 32)
    return InitDriver([kernel], layout_of([kernel], "init_particles"), folder=folder)


def _draw(driver, rel, consts, *, sl=slice(None), pid_offset=0):
    release_g = np.ascontiguousarray(np.maximum(rel, 0).astype(np.uint64)[sl])
    n = release_g.shape[0]
    out = {"w_col": np.zeros(n)}
    driver(np.ones(n, bool), pid_offset=pid_offset, release_g=release_g, g=0, real_id=0, t=0.0,
           dt=600.0, time_dir=1.0, seeds=[12345], consts=np.array(consts), particle={}, out=out)
    return out["w_col"]


def test_drawing_init_kernel_g4(tmp_path):
    """A lognormal speed drawn once at release (median 100 m/day, ``sigma_ln = 0.5``, module
    id 32, key ``comp_code(0, 0, 32)``): the pinned values of the first three particles,
    compiled = the Python kernel bit for bit, a shard split at 377 equals the whole, a
    release before step 0 draws with step 0; the uniform of particle 0 at step 0.

    Mutant of the kernel: ``comp_code(module_id, 0, 0)`` -> red."""
    rel = np.random.default_rng(5).integers(-3, 50, 1000)
    assert rel[:3].tolist() == [32, 39, -2]
    inputs = ("const.median", "const.sigma_ln", "seed", "real_id", "pid", "release_g",
              "module_id")
    driver = _draw_driver(phys.init_w_lognormal, inputs, tmp_path / "lognormal")
    consts = [100.0 / DAY, 0.5]
    w = _draw(driver, rel, consts)
    for got, want in zip(w[:3] * DAY, LOGNORMAL_W_DAY):
        assert abs(got - want) <= 5e-10
    python = np.array([phys.init_w_lognormal(100.0 / DAY, 0.5, np.uint64(12345), np.uint64(0),
                                             np.uint64(i), np.uint64(max(r, 0)), np.uint64(32))
                       for i, r in enumerate(rel)])
    assert w.tobytes() == python.tobytes()
    shards = np.concatenate([_draw(driver, rel, consts, sl=slice(0, 377)),
                             _draw(driver, rel, consts, sl=slice(377, None), pid_offset=377)])
    assert shards.tobytes() == w.tobytes()
    assert w[2] == phys.init_w_lognormal(100.0 / DAY, 0.5, 12345, 0, 2, 0, 32)

    uniform = _draw_driver(phys.init_w_draw, ("const.w", "seed", "real_id", "pid", "release_g",
                                              "module_id"), tmp_path / "uniform")
    u = _draw(uniform, np.zeros(3, np.int64), [1.0])
    assert abs(u[0] - UNIFORM_PID0) <= 1e-15
    assert u[0] == ops.rng_uniform01(12345, 0, 0, 0, ops.comp_code(0, 0, 32))
    assert math.isclose(u[0], 0.42254896665105235, rel_tol=0.0, abs_tol=0.0)


def test_constants_of_two_modules_with_one_name(tmp_path):
    """Two modules (ids 71 and 72) whose init kernels both read ``const.w``: each kernel
    reads its own module's value (1.0 and 2.0), whatever the order of the kernels.

    Mutant of the template: the constants not keyed by the module (``_vocabulary`` without
    the module check) -> red (both kernels read the last ``w``)."""
    for order in ((71, 72), (72, 71)):
        kernels = [bind_kernel(KernelSpec("init_particles", phys.init_w, ("const.w",),
                                          (f"w_{mid}",)), mid) for mid in order]
        layout = layout_of(kernels, "init_particles")
        assert sorted(layout.constants) == sorted([constant_key(71, "w"), constant_key(72, "w")])
        driver = InitDriver(kernels, layout, folder=tmp_path / f"two_{order[0]}")
        values = {constant_key(71, "w"): 1.0, constant_key(72, "w"): 2.0}
        n = 5
        out = {name: np.full(n, SENTINEL) for name in driver.outputs}
        driver(np.ones(n, bool), pid_offset=0, release_g=np.zeros(n, np.uint64), g=0,
               real_id=0, t=0.0, dt=600.0, time_dir=1.0, seeds=[0, 0],
               consts=np.array([values[k] for k in layout.constants]), particle={}, out=out)
        np.testing.assert_array_equal(out["w_71"], 1.0)
        np.testing.assert_array_equal(out["w_72"], 2.0)
