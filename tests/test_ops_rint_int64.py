"""``ops.rint`` and the ``int64`` outputs of the physics kernels.

A kernel computes in float64, where every integer of magnitude up to ``2**53``
is exact.  ``ops.rint`` gives it the nearest integral value (ties to even).  An
output for an ``int64`` property is stored only when it is integral and within
``2**53``: the ``update_state``, ``post_step`` and ``post_resolve`` drivers cast
under that guard and flag the particles that fail it, the float64 output of an
``init_particles`` kernel is checked and cast by the caller, and either stops
the run with one message, for the smallest such particle.  The start of a run
refuses an ``int64`` value beyond the bound, so a kernel reads the property
exactly.  A driver that stores no ``int64`` keeps its text.

The runs use the 3-D z-level case of ``tests/_column_runs.py`` with the module
``int64_probe`` (``tests/_int64_probe.py``).  Each test names in its docstring
the change of the code that turns it red.
"""
from __future__ import annotations

import hashlib
import math
import re
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numba
import numpy as np
import pytest
import yaml
from numba import njit

from kelp.api import KernelSpec, PropertySpec, ops
from kelp.backends.numba import hook_drivers as hd
from kelp.backends.numba import ops_numba
from kelp.backends.numba.driver_gen import bind_kernel
from kelp.engine import registry
from tests import _column_runs as cr
from tests import _int64_probe as probe
from tests._int64_probe import Int64Probe

TWO53 = 2 ** 53
VALID = ("valid: an integral value with |value| <= 2**53 (round with ops.rint or "
         "ops.floor)")
#: hook -> the kernel of the plain probe
KERNELS = {"update_state": "probe_update", "post_step": "probe_post",
           "post_resolve": "probe_resolve", "init_particles": "probe_init"}
WRITE_HOOKS = ("update_state", "post_step", "post_resolve")


@pytest.fixture
def sandbox(monkeypatch):
    """An empty runtime registry with the probe, and no ``KELP_GENERATED_DIR`` (each run's
    drivers go beside its output)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    registry.register_module(Int64Probe)
    return monkeypatch


def _message(value, *, kernel, pid, step, prop="qn", module="int64_probe"):
    return (f"modules.{module}: the kernel {kernel} returned {value!r} for the int64 property "
            f"{prop} of particle {pid} at step {step}; {VALID}")


# ---------------------------------------------------------------------------
# 1. ops.rint
# ---------------------------------------------------------------------------

@njit
def _rint_all(x):
    out = np.empty(x.shape[0], dtype=np.float64)
    for i in range(x.shape[0]):
        out[i] = ops.rint(x[i])
    return out


def _bits(a):
    return np.asarray(a, dtype=np.float64).view(np.uint64)


def _assert_same_bits(got, want):
    got, want = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    nan = np.isnan(want)
    np.testing.assert_array_equal(np.isnan(got), nan)
    np.testing.assert_array_equal(_bits(got[~nan]), _bits(want[~nan]))


def test_rint_table():
    """``ops.rint`` on a table (ties to even, the sign of a zero kept, infinities and NaN
    passed through), on random values and on every half up to 1000: Python, compiled and
    ``np.rint`` give the same bits; of an integer it is a ``float``.

    Mutants: ``floor(x + 0.5)`` -> red at 2.5, -0.5 and 0.49999999999999994; the Python body
    returning a zero ``x`` as given -> red (the integer 0 comes back)."""
    ops_numba.register_physics_modules((__name__,))
    x = [0.5, 1.5, 2.5, -0.5, -2.5, 0.49999999999999994, 4503599627370495.5, -0.4, -0.0,
         2.0 ** 53, math.inf, -math.inf, math.nan]
    want = [0.0, 2.0, 2.0, -0.0, -2.0, 0.0, 4503599627370496.0, -0.0, -0.0,
            2.0 ** 53, math.inf, -math.inf, math.nan]
    _assert_same_bits([ops.rint(v) for v in x], want)
    _assert_same_bits(_rint_all(np.array(x)), want)
    rng = np.random.default_rng(20261221)
    values = np.concatenate([rng.uniform(-1e6, 1e6, 100_000),
                             rng.uniform(-2.0 ** 60, 2.0 ** 60, 100_000),
                             np.arange(-999, 1000) + 0.5])
    _assert_same_bits([ops.rint(v) for v in values.tolist()], np.rint(values))
    _assert_same_bits(_rint_all(values), np.rint(values))
    for given, result in ((0, 0.0), (3, 3.0), (-2, -2.0)):
        assert ops.rint(given) == result and type(ops.rint(given)) is float


# ---------------------------------------------------------------------------
# 2-4. configured runs
# ---------------------------------------------------------------------------

def _config(tmp_path, settings, *, offset=None, n_steps=3):
    mesh, data = cr.zlevel_case(tmp_path / "data")
    path = cr.config(tmp_path / "run", mesh, data, integrator="euler",
                     modules={"int64_probe": settings}, n_steps=n_steps)
    if offset is not None:
        doc = yaml.safe_load(path.read_text())
        doc["data"]["particle_offset"] = offset
        path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def _run(path):
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(path)))


@pytest.mark.parametrize("hook", WRITE_HOOKS + ("init_particles",))
@pytest.mark.parametrize("value", [2.0 ** 53, -(2.0 ** 53), 2.0 ** 53 - 1.0, -(2.0 ** 53 - 1.0),
                                   -0.0],
                         ids=["top", "bottom", "odd_top", "odd_bottom", "minus_zero"])
def test_int64_stored_exactly(sandbox, tmp_path, hook, value):
    """A kernel of each hook that returns ``+-2**53``, ``+-(2**53 - 1)`` or ``-0.0`` for an
    ``int64`` property: the restart holds it exactly, as ``int64``.

    Mutants: the bound taken as ``|x| < 2**53`` -> red (refused); the cast through ``float32``
    -> red (``2**53 - 1`` stored as ``2**53``)."""
    paths = cr.run(_config(tmp_path, {"hook": hook, "value": value}))
    got = cr.restart_arrays(paths["restart"])["extra_qn"]
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, np.full(len(cr.SEEDS), int(value)))


def test_int64_rounded_by_the_kernel(sandbox, tmp_path):
    """``ops.rint(2.5)`` in the kernel is stored as 2 (ties to even).

    Mutant: the compiled ``rint`` as ``floor(x + 0.5)`` -> red (3)."""
    paths = cr.run(_config(tmp_path, {"form": "rint", "value": 2.5}))
    got = cr.restart_arrays(paths["restart"])["extra_qn"]
    np.testing.assert_array_equal(got, np.full(len(cr.SEEDS), 2))


def test_int64_property_read_back(sandbox, tmp_path):
    """A kernel that reads the ``int64`` property it writes: ``qn + 3`` over four steps is 12,
    in an uncut run and in one cut after step 2 and resumed (the restart holds ``qn``)."""
    from tests import _resume_helpers as rh
    paths = cr.run(_config(tmp_path / "a", {"form": "count", "value": 3.0}, n_steps=4))
    np.testing.assert_array_equal(cr.restart_arrays(paths["restart"])["extra_qn"],
                                  np.full(len(cr.SEEDS), 12))
    cut = _config(tmp_path / "b", {"form": "count", "value": 3.0}, n_steps=4)
    assert rh.jobs(cut, [2]) == [75, 0]
    restart = rh._discover_outputs(cut.parent)[2]
    np.testing.assert_array_equal(cr.restart_arrays(restart)["extra_qn"],
                                  np.full(len(cr.SEEDS), 12))


def _n_records(path):
    from kelp.writers import load_trajectories
    return np.asarray(load_trajectories(str(path))["lon"]).shape[1]


@pytest.mark.parametrize("hook", WRITE_HOOKS)
@pytest.mark.parametrize("settings, value, pid", [
    ({"value": 2.5}, 2.5, 1000),
    ({"value": 2.0 ** 53 + 2.0}, 2.0 ** 53 + 2.0, 1000),
    ({"value": 2.0, "bad_pids": [1003]}, 2.5, 1003),
], ids=["half", "beyond", "slot3"])
def test_int64_guard_stops(sandbox, tmp_path, hook, settings, value, pid):
    """2.5 and ``2**53 + 2`` returned for an ``int64`` property stop the run in step 0, before
    the record of that step, naming the module, the kernel, the value, the property, the
    particle (``data.particle_offset`` 1000: slot 3 is particle 1003) and the step.

    Mutants: the cast without the guard -> red (2 stored, no error); ``module_of`` not passed
    by the builder of the step -> red (``modules.101``); the particle without the offset ->
    red (3)."""
    path = _config(tmp_path, {"hook": hook, **settings}, offset=1000)
    with pytest.raises(ValueError) as err:
        _run(path)
    assert str(err.value) == _message(value, kernel=KERNELS[hook], pid=pid, step=0)
    assert _n_records(path.parent / "out.nc") == 0


def test_int64_guard_stops_a_later_step(sandbox, tmp_path):
    """``qn + 2**52`` per step: the steps 0 and 1 store ``2**52`` and ``2**53``, step 2 stops,
    and the store holds no record of step 2 (NetCDF records flushed at every step).

    Mutant: the check after the record, or no check -> red."""
    path = _config(tmp_path, {"form": "count", "value": 2.0 ** 52}, n_steps=5)
    doc = yaml.safe_load(path.read_text())
    doc["numerics"]["output_flush_every"] = 1
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    with pytest.raises(ValueError) as err:
        _run(path)
    assert str(err.value) == _message(3 * 2.0 ** 52, kernel="probe_update_count", pid=0, step=2)
    assert _n_records(path.parent / "out.nc") == 2


def _statistics():
    return {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
            "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}


def _add_section(path, **sections):
    doc = yaml.safe_load(path.read_text())
    for key, value in sections.items():
        doc.setdefault(key, {}).update(value)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def test_int64_record_restart_concat(sandbox, tmp_path):
    """``2**53 - 1`` in a written ``int64`` property under ``output_float32`` with statistics:
    the records, the restart and the merge of two shards hold it exactly, as ``int64``.

    Mutant: the property recorded as ``float32`` with the other records -> red."""
    repo_utils = str(Path(__file__).resolve().parents[1] / "utils")
    sandbox.syspath_prepend(repo_utils)
    import concat_trajectories
    import split_seeds
    value = TWO53 - 1
    settings = {"value": float(value), "to_write": True}

    def configured(folder):
        path = _config(folder, settings)
        _add_section(path, numerics={"output_float32": True}, statistics=_statistics(),
                     data={"output_path": str(path.parent / "out.zarr")})
        return path

    whole_cfg = configured(tmp_path / "whole")
    whole = cr.run(whole_cfg)
    record = _qn_records(whole["traj"])
    assert record.dtype == np.int64
    np.testing.assert_array_equal(record[:, -1], np.full(len(cr.SEEDS), value))
    np.testing.assert_array_equal(cr.restart_arrays(whole["restart"])["extra_qn"],
                                  np.full(len(cr.SEEDS), value))
    split_seeds.main([str(whole_cfg.parent / "seeds.dat"), "--shards", "2",
                      "--outdir", str(tmp_path / "shards")])
    parts = []
    for k, seeds in enumerate(sorted((tmp_path / "shards").glob("seeds_shard*.dat"))):
        path = configured(tmp_path / f"shard_{k}")
        _add_section(path, data={"inicloud": str(seeds)})
        parts.append(cr.run(path)["traj"])
    assert len(parts) == 2
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    got = _qn_records(merged)
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, record)


def _qn_records(path):
    from kelp.writers import load_trajectories
    return np.asarray(load_trajectories(str(path))["qn"])


def _generations(folder):
    """The committed generations of the statistics store of the run in ``folder``."""
    from kelp.statistics import open_statistics
    store = folder / "out_stats.zarr"
    if not store.exists():
        return 0
    try:
        open_statistics(str(store))
    except ValueError:
        return 0
    return 1


@pytest.mark.parametrize("hook", ["update_state", "init_particles"])
def test_int64_stop_leaves_no_record_or_statistics(sandbox, tmp_path, hook):
    """A refusal at step 2 (the ``int64`` count passing ``2**53``; a particle released at step
    2, refused by its init kernel): the store holds the records of the steps 0 and 1 only and no
    statistics generation is committed.

    Mutant (update_state): the cast without the guard -> red (no error)."""
    if hook == "update_state":
        path = _config(tmp_path, {"form": "count", "value": 2.0 ** 52}, n_steps=5)
        want = _message(3 * 2.0 ** 52, kernel="probe_update_count", pid=0, step=2)
    else:
        path = _config(tmp_path, {"hook": hook, "value": 2.0, "bad_pids": [1001]}, offset=1000,
                       n_steps=5)
        dt = yaml.safe_load(path.read_text())["numerics"]["dt"]
        seeds = [(*row, 2.0 * dt if i == 1 else 0.0) for i, row in enumerate(cr.SEEDS)]
        (path.parent / "seeds.dat").write_text(
            "".join(" ".join(repr(float(x)) for x in row) + "\n" for row in seeds))
        want = _message(2.5, kernel="probe_init", pid=1001, step=2)
    _add_section(path, numerics={"output_flush_every": 1}, statistics=_statistics())
    with pytest.raises(ValueError) as err:
        _run(path)
    assert str(err.value) == want
    assert _n_records(path.parent / "out.nc") == 2
    assert _generations(path.parent) == 0


def _direct(tmp_path, qn):
    """``run_single_realization`` of the configured probe on a start state with ``qn``."""
    from kelp.engine import preflight
    from kelp.tracking import extract_time_info, run_single_realization
    from kelp.writers import TrajectoryWriter
    from tests.test_column_step_runs import _direct_inputs
    cfg, mesh, ds, reader, state = _direct_inputs(tmp_path / "case",
                                                  {"modules": {"int64_probe": {}}})
    n = state.n_particles
    ctx = preflight.build_context(
        cfg, mesh, dt=cfg.numerics.dt, time_dir=1.0, integrator="rk2", time_units="seconds",
        calendar=None, t_first=0.0, t_last=cfg.numerics.dt, n_particles=n, particle_offset=0,
        release_step=None, seed_path=None, first_record=None)
    resolved = preflight.preflight_modules(registry.resolve_config(cfg), ctx,
                                           diffusion=cfg.numerics.diffusion)
    values = np.zeros(n, dtype=np.int64)
    values[:len(qn)] = qn
    state = state.replace(extras=type(state.extras)({"qn": values}))
    times, file_dt = extract_time_info(ds)
    before = sorted(p for p in tmp_path.rglob("*"))
    try:
        return run_single_realization(
            mesh=mesh, ds=ds, reader=reader, init_state=state, mode=cfg.mode,
            numerics=cfg.numerics, start_time_idx=0, n_steps=2, n_time_total=ds.sizes["time"],
            temporal_interp=True, file_times=times, file_dt=file_dt, modules=resolved,
            generated_folder=tmp_path / "drivers")
    finally:
        _direct.new_files = sorted(set(tmp_path.rglob("*")) - set(before))


@pytest.mark.parametrize("bad", [TWO53 + 2, -TWO53 - 1, np.iinfo(np.int64).min],
                         ids=["above", "below", "lowest"])
def test_int64_start_check(sandbox, tmp_path, bad):
    """A start state whose ``int64`` property holds a value beyond ``2**53`` for the particle 1
    is refused before any output (no file, also no driver), naming the particle and the
    module; the same state with ``2**53`` runs.  The lowest ``int64`` is refused too.

    Mutants: no start check -> red (the run starts); the check as ``np.abs(v) > 2**53`` -> red
    on the lowest value, whose magnitude overflows."""
    with pytest.raises(ValueError) as err:
        _direct(tmp_path, [0, bad])
    assert str(err.value) == (f"init_state.extras['qn']: particle 1 holds {bad}, beyond 2**53 for "
                              "the int64 property of the module int64_probe; valid: |value| <= "
                              "2**53")
    assert _direct.new_files == []


def test_int64_start_check_accepts_the_bound(sandbox, tmp_path):
    """``2**53`` and ``-2**53`` in the start state run."""
    _direct(tmp_path, [TWO53, -TWO53])


def test_int64_start_check_names_the_shard_particle():
    """``_start_extras`` names ``particle_offset`` + the smallest slot; without the owners of
    the properties the module is ``?``.

    Mutant: the slot without the offset -> red."""
    from kelp.core.particles import make_state
    from kelp.tracking import _start_extras
    state = make_state(np.zeros(4), np.zeros(4), np.zeros(4))
    state = state.replace(extras=type(state.extras)(
        {"qn": np.array([0, 0, TWO53 + 4, TWO53 + 2], dtype=np.int64)}))
    with pytest.raises(ValueError, match=re.escape(
            f"particle 1002 holds {TWO53 + 4}, beyond 2**53 for the int64 property of the "
            "module ?; valid")):
        _start_extras(state, (PropertySpec("qn", "int64", to_write=False),), None,
                      beach_enabled=False, resumed=False, particle_offset=1000)


@pytest.mark.parametrize("initial", [TWO53 + 2, -TWO53 - 1, 2.0 ** 60])
def test_int64_initial_beyond_the_bound_refused(initial):
    """``PropertySpec.initial`` of an ``int64`` property beyond ``2**53`` is refused.

    Mutant: the check dropped -> red."""
    from kelp.core.properties import check_property_specs
    with pytest.raises(ValueError) as err:
        check_property_specs([PropertySpec("qn", "int64", initial=initial, to_write=False)])
    assert str(err.value) == (f"property 'qn': initial {initial!r} is beyond 2**53 for an int64 "
                              "property; valid: |initial| <= 2**53 (exact in the float64 the "
                              "driver passes)")


# ---------------------------------------------------------------------------
# 5. the drivers called directly
# ---------------------------------------------------------------------------

def _bound(settings):
    module = Int64Probe.parse_config(settings)
    return module, tuple(bind_kernel(k, module.module_id) for k in module.kernels())


def _consts(layout, module):
    values = module.constants()
    return np.array([values[key.partition(":")[2]] for key in layout.constants])


def _call_driver(hook, driver, consts, n, written, *, pid_offset=0, g=0, mask=None):
    """One call of the driver of ``hook`` on ``n`` ALIVE particles of step ``g``."""
    ones, zeros = np.ones(n, dtype=np.int8), np.zeros(n, dtype=np.int8)
    common = dict(release_g=np.zeros(n, dtype=np.uint64), pid_offset=pid_offset, seeds=None, g=g,
                  real_id=0, t=0.0, dt=60.0, time_dir=1.0, consts=consts if len(consts) else None,
                  particle={}, written=written)
    mask = np.ones(n, dtype=bool) if mask is None else mask
    if hook == "update_state":
        return driver(np.where(mask, ones, zeros), **common)
    codes = dict(status0=ones, reason0=zeros, status=ones, reason=zeros)
    if hook == "post_step":
        return driver(mask, z_top=0.0, z_bot=np.full(n, 90.0), **codes, **common)
    return driver(mask, status_base=ones, reason_base=zeros, **codes, **common)


_DRIVERS = {"update_state": "UpdateDriver", "post_step": "PostDriver",
            "post_resolve": "ResolveDriver"}


def _make(hook, module, kernels, folder, **kw):
    layout = hd.layout_of(kernels, hook, properties=module.properties())
    return getattr(hd, _DRIVERS[hook])(kernels, layout, folder=folder, **kw), layout


@pytest.mark.parametrize("hook", WRITE_HOOKS)
def test_int64_message_smallest_slot(tmp_path, hook):
    """1000 particles, two of them (517 and 211) with a value that is not integral, up to 8
    threads, 20 calls: the message always names particle 211, and by its id 101 the module of a
    driver built without ``module_of``.

    Mutant: the last flagged slot reported -> red (517)."""
    module, kernels = _bound({"hook": hook, "value": 2.0, "bad_pids": [517, 211]})
    driver, layout = _make(hook, module, kernels, tmp_path)
    threads = numba.get_num_threads()
    numba.set_num_threads(min(8, numba.config.NUMBA_NUM_THREADS))
    try:
        for _ in range(20):
            with pytest.raises(ValueError) as err:
                _call_driver(hook, driver, _consts(layout, module), 1000,
                             {"qn": np.zeros(1000, dtype=np.int64)}, g=4)
            assert str(err.value) == _message(2.5, kernel=KERNELS[hook], pid=211, step=4,
                                              module="101")
    finally:
        numba.set_num_threads(threads)


@pytest.mark.parametrize("hook", WRITE_HOOKS)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf], ids=["nan", "inf", "-inf"])
def test_int64_not_finite_refused(tmp_path, hook, value):
    """NaN and the infinities are refused; a call whose particles are all outside the mask
    stores and refuses nothing.

    Mutant: the bound dropped -> red (an infinity equals its floor)."""
    module, kernels = _bound({"hook": hook, "value": value})
    driver, layout = _make(hook, module, kernels, tmp_path, module_of={101: "int64_probe"})
    consts = _consts(layout, module)
    with pytest.raises(ValueError) as err:
        _call_driver(hook, driver, consts, 3, {"qn": np.zeros(3, dtype=np.int64)}, pid_offset=7)
    assert str(err.value) == _message(value, kernel=KERNELS[hook], pid=7, step=0)
    kept = np.array([5, 6, 7], dtype=np.int64)
    _call_driver(hook, driver, consts, 3, {"qn": kept}, mask=np.zeros(3, dtype=bool))
    np.testing.assert_array_equal(kept, [5, 6, 7])


def test_int64_integer_output_guarded_as_float(tmp_path):
    """A kernel may return an integer instead of a float: 7 is stored, and the lowest ``int64``
    (particle 1) is refused.

    Mutant: the guard on the kernel's own integer -> red (its magnitude overflows to itself,
    which is below the bound)."""
    kernels = (bind_kernel(KernelSpec("update_state", probe.probe_lowest, ("pid",), ("qn",)),
                           101),)
    module = Int64Probe.parse_config({})
    driver, _layout = _make("update_state", module, kernels, tmp_path)
    qn = np.zeros(1, dtype=np.int64)
    _call_driver("update_state", driver, np.zeros(0), 1, {"qn": qn})
    np.testing.assert_array_equal(qn, [7])
    with pytest.raises(ValueError, match=r"returned -9\.223372036854776e\+18 .* of particle 1 "):
        _call_driver("update_state", driver, np.zeros(0), 3, {"qn": np.zeros(3, dtype=np.int64)})


def test_int64_store_under_a_mask_with_a_stored_flag(tmp_path):
    """An ``int64`` property of ``restart=False`` under a write mask: stored (with its stored
    flag) where the mask is set, its old value, no flag and no refusal elsewhere, also where
    the value the kernel returns is not integral.

    Mutant: the guarded store rendered outside the mask -> red (the run stops)."""
    kernel = KernelSpec("update_state", _masked_value, ("pid",), ("qf", "mask.set"),
                        write_when=(("qf", "mask.set"),))
    kernels = (bind_kernel(kernel, 101),)
    spec = PropertySpec("qf", "int64", restart=False)
    layout = hd.layout_of(kernels, "update_state", properties=(spec,))
    assert layout.written == (("qf", "int64"),) and layout.stored == ("qf",)
    driver = hd.UpdateDriver(kernels, layout, folder=tmp_path)
    qf, stored = np.full(4, -9, dtype=np.int64), np.zeros(4, dtype=np.uint8)
    n = 4
    driver(np.ones(n, dtype=np.int8), release_g=np.zeros(n, dtype=np.uint64), pid_offset=0,
           seeds=None, g=0, real_id=0, t=0.0, dt=60.0, time_dir=1.0, written={"qf": qf},
           stored={"qf": stored})
    np.testing.assert_array_equal(qf, [0, -9, 2, -9])
    np.testing.assert_array_equal(stored, [1, 0, 1, 0])


def _masked_value(pid):
    """``pid`` under the mask "even particle"; ``pid + 0.5`` (not integral) for an odd one."""
    odd = pid * 0.5 != ops.floor(pid * 0.5)
    return (pid + ops.select(odd, 0.5, 0.0), ops.select(odd, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 6. the drivers that store no int64
# ---------------------------------------------------------------------------

_KINDS = {"init_particles": "init", "vertical_velocity": "column", "post_step": "post",
          "velocity_add": "add", "update_state": "update", "post_resolve": "resolve",
          "velocity_lock": "lock"}
#: the library versions the fingerprints below were computed with, the JIT on
_VERSIONS = ("3.13.13 | packaged by conda-forge | (main, Apr  8 2026, 02:00:33) [GCC 14.3.0]",
             "0.65.1", "0.47.0", "2.4.6")
#: driver -> (sha256 of its source, its fingerprint), of every driver of the configurations of
#: ``identity_drivers``, computed by it on the version before ``ops.rint`` and the ``int64``
#: outputs existed, or, for a kernel changed since, without the root ``rint``
#: (``#k``: another source of the same kernels)
IDENTITY = {
    "init init_w_constant": (
        "cb276004f6d4e2b622ab11c80a3f0c8b7ba7ef1e386ce65951b17ee77c1459da",
        "655edcbc4a2017046e97a8e93c162789"),
    "column w_term": (
        "70114f8bc08370b4cd0ee327f7d228106a12589255cf09948d81b5bddc1bfd30",
        "01fb6b33a5f039b377b81a9c83ced343"),
    "column w_term#2": (
        "a6caa4db336b1455ed486913435d960b949ce0ba273491331364be312bdbd969",
        "380a010b2bb66e910a5cc10e36c43f96"),
    "init init_w_column": (
        "8131792de612dae3c4bac83a6690c1f149764080e17bce1aab86f394a6f2fd55",
        "b7471612b9b2ca368d224bef4a0bec2c"),
    "init init_w_column#2": (
        "6d57b6b3a9a03a6994a86a74f469745f969c266ffad058afd6941aa8dd1feb04",
        "546112ad7e7bea66f0a6492381390688"),
    "init init_w_uniform": (
        "9b35aabd246c8644a7add8db286367136e580edaca5ea68e32ada21020bcd127",
        "431cadb6201efa157e696db5a0744ff2"),
    "init init_w_normal": (
        "2618700d1530614857f5b7c858a2caed2e3d0fb0d80ffdd2a6103ff575cc51c5",
        "130023f4d3282fc0dc5bfce5316ba02a"),
    "init init_w_lognormal": (
        "d69bfdd7c1decc35a5b9b07ee1559edd2f7b04b4cc4f9a771559c61b7ff75f81",
        "55c16ee79dfc69517c0e560c94318953"),
    "post reentrain": (
        "9eede48e6206a8434d43e2e8648fa4eed8e246e6af36b2b26ed72902b6716e71",
        "ed46bd876525879bdffca4af56be0604"),
    "init init_w": (
        "e7e09bed1d8c5ea93be7d77280759509c72e9ae5899ca653dd3e93eebe1bf005",
        "9f393d8d2fbf16ee379a122b7c7bc469"),
    "init init_w_draw": (
        "84cff92031709b44d5630520f9c2143894c80b13f44518d8e2bbec39c3e4da9e",
        "c7655c32857f74583e2d592d7a143594"),
    "init echo_float+echo_uint": (
        "ecd1c613c92a904435fbf99bad05e0fd7ba4f2e6066c2ccaa893aa2bcccd4d70",
        "ef28faa1be00b568278e9a8a22c677b5"),
    "init echo_float+echo_uint#2": (
        "ecbfa17001009d810dd4ade35457573a062e718292efb83323bbcb1480f867ae",
        "2a9e1ab5b3feaaf06d9043af10e0c0e3"),
    "column echo_term": (
        "43cc3631821590e5e6da1f4ec61e3b1fe06c334bdd4ab84169022a3277ce1054",
        "df0a1886ab656f53f0dbf2c26eb1bab5"),
    "post sea_ice_post": (
        "f4229e753fcf963687fee2ab8fd3e86410dc23291eccf8b46feab532d9a7facc",
        "e347ad5e0ae4af510c5a2a7b36cff6b2"),
    "resolve sea_ice_pure_book": (
        "64f56f5c647c35b71b8ce715596c2faa599e5c3f4a949400b4bb10dbdc2a5673",
        "5e5da52acba713685b3442d823bedba7"),
    "resolve sea_ice_pure_book_diag": (
        "72e5a7d6b52712bc61368ec44c9babcae50c6c79329f7d17bd38001a469c5dfa",
        "7fb462383ee416c51a42f75982dfad33"),
    "resolve sea_ice_pure_book_diag_thick": (
        "4247649a762dc989133cddc780b041ed6d8d00ab737d571c9307c36d2c84c642",
        "644fef5ebea73f69090ceaff7a9b220e"),
    "post sea_ice_two_state_post_2d": (
        "67672a1deea9d05471f57676f6f115597a597798d38b7acc51451e4233de0c5f",
        "cf62415f309261db454904db4603b108"),
    "resolve sea_ice_two_state_book": (
        "a1114088c3cec4de588b9a85d40f5810f5d24c5e803687fd18df4787d055753d",
        "85affe77c1067a2628a5ec9c6dcbf899"),
    "lock sea_ice_lock": (
        "4ed34c2946640f6f7ee8f110e2bdc211544ed3051c6435f57fd3419034031607",
        "bba4e0f799bf9710e97804606bd6448e"),
    "resolve sea_ice_two_state_book_diag": (
        "e00baa038454a2e1f7cab4c0b8956cb97451e9146a301d088206ca61582a8aa4",
        "18c1e9de988dbe4065c3ffe824fe9cdd"),
    "resolve sea_ice_two_state_book_diag_thick": (
        "aed4264b670b0701ccf7057e7f476dba494ae7eadd554f4495b2e31b9636ae12",
        "e65fd7e223bb32e225a3510a5d7bd820"),
    "init sea_ice_init_state": (
        "fb1881d32995dd118031c9a421600f489bcc0818343d8af73538ca951562a615",
        "4b13eedf947943fbae31d3a02f305982"),
    "post sea_ice_two_state_post_2d_counts": (
        "3a830f55f4534dd86ffce5ce76e84fd19b559b3251084129a73a1ab38765bd8e",
        "a7d2492f136d86c93cfa036338c67dc7"),
    "resolve sea_ice_two_state_book_counts": (
        "55cc9f27dd3157a8fd815cc6936f80667755bc99fb0b71e38df13bbb6f9e23c1",
        "3d23e1daf8d170d2cacc054dea3a022c"),
    "resolve sea_ice_two_state_book_counts_diag": (
        "80adaa4a6a25d487e62bf987c0db446cf6cf1965e32e5496c8f49c223766369f",
        "daf1d1de562ff8d9f2fd12898a3e769f"),
    "resolve sea_ice_two_state_book_counts_diag_thick": (
        "c7b221115da9456c7ea488ce695d5a0f408106015bb932783688ae3f4115fd85",
        "3d4678dd067505d66032f62edcbb53c5"),
    "post sea_ice_two_state_post_3d": (
        "792137512ac60da4dd5006975cc7cecc8f0c8016fd40ce5fcfe05e5c06c542f7",
        "e28237026e65a4928bde3b68e6dd5d13"),
    "post sea_ice_two_state_post_3d_counts": (
        "9a6d75cc6d4fd5a71fd91853a7a9d29eca321817851f8cb6c5f756f077931d6d",
        "9e878a2228a9b97db36fbee8b46b8ad6"),
    "column w_solar_switch": (
        "1bf1c3f6e764883cb954dd662527537c215eb7d4abb47ea8b76aa0b27460fcab",
        "757c60e2450db315d1eb1d1904a43493"),
    "update dvm_phase_of": (
        "75d318b0c1fea17f43cd60a969c3955ce1d1e6d3ea6d06ea66c5e699e2683c4c",
        "38467de1ef073dd43c0063970234ffdc"),
    "column w_fixed_band": (
        "d621f37a26ff31d87924f15bf5d8cbcd263fef1bb7797c5c38d7d5a0f5285211",
        "acd414f8746b8f5de1f18cabcee5e3bb"),
    "column w_isolume": (
        "b993d88bdfd066f80eb795392097e81ee091c5c7d343bd8f3ac95723bc8be80d",
        "6e1bcf26c7383271f4aa2b00a228212a"),
    "column w_isolume_solar_chl": (
        "a4c1e42c36b366c0051230a4d4b4def99401dabe96fc8d5f572146d6b701ee74",
        "554fa81e4859c090248207f3eeeb2390"),
    "column w_isolume_field": (
        "61e6ea8682ee3bd5433efcbab86714a90af0357d98d5b356f8561cf1bcce4f44",
        "c30d7410f32d7634e822067bf6aa79f0"),
    "column w_isolume_field_chl": (
        "e5eaa3c3234e0f56c8939ab6f203723be436e40bda92719f58c16ca48d8c2781",
        "01dcf87ab582c70f5f6fd1a596f05751"),
    "add windage_2d_absolute": (
        "48a468b41aeccf1ee9a2b977fc70f8227645ca20de5297975348b8a7ca7035ac",
        "f326d8e7f6b06837fee061236528bb93"),
    "add windage_2d_absolute#2": (
        "ce3c3b269412929c908976b3523cab256d0ccb66fcafbdf9be56a3ded1f14896",
        "cc5a4df7409c476cbd775b78c55b785c"),
    "init init_wind_factor": (
        "5f7fc361a64273654e8eff8aee6d424662e6ae09e8201cd549f3d8bd9fdd3971",
        "ee4dfdb80b1ef358879666b3253b6b5e"),
    "add windage_2d_relative": (
        "cd6aae8b82a05c34ea541c97f3323e1fe42366b5456d8318aca016a2e4ddec71",
        "7bebae273fdabed50cf545ddf1618d2f"),
    "add windage_2d_relative#2": (
        "1c5545b174a1cc61fdc7c279d1dd568c64af867d31f6475aa7e52bfb6b887a74",
        "c0a10700f35d4ce17a3c13af76f8755f"),
    "add windage_taper_absolute": (
        "bb972e753ab1febcac4847735bbfebe3cf1790f6604daf65dc962c0fd3b121bb",
        "60d0be38e78fcfa2edf4d8f4d2981cde"),
    "add windage_taper_absolute#2": (
        "2e8b2b16f2fbe486abf29796cc4412d4f81087699214e8f0c9935871a2979c05",
        "09c557daf727bed036faab7401efcc8f"),
    "add windage_taper_relative": (
        "c17867eb9247a0dcd645098435ab9df4ea3e7c54b83a136d51b90065a8c4338c",
        "32e033cc93885045c8778ac0dddbcee3"),
    "add windage_taper_relative#2": (
        "c7e66420cdaae6f9115864337a8d050455e3f4f4b151bc5604c05bd28a23bb8d",
        "3f7fb231749dad397f547caa847a9ab7"),
    "add windage_surface_only_absolute": (
        "652c2c827e58f3c370a890e6e38e14520408cfa1575ac12de99fe4884720af4b",
        "6bdc45010706cd0adf46bfcc0a067599"),
    "add windage_surface_only_absolute#2": (
        "b1fe6a58f75c32bb7f11988b9b77872687dfd458ed7ffb94c57a4f8c56668bd4",
        "d509ae4f2be4023d19ff5de446b94213"),
    "add windage_surface_only_relative": (
        "cd264ad68fe1d73eec1b8225ad361ae2621192e8dc138395efe56a2511b1f212",
        "27f811c6b5649039ed8855e2be32641b"),
    "add windage_surface_only_relative#2": (
        "e47096dc166c836cb065ef61126dfd4f1531f5f82ef5f8445d10cb47acdeb430",
        "5db984368a5fb4ee1fc270be0b14d10c"),
    "add stokes_phillips_zero": (
        "0a809386f91e7a33af3352afb4bd69b486375f6903eed2437d86be5baf1f5477",
        "37c845cdf57613b1c0d76b23b5618c6c"),
    "update count_missing": (
        "30909ef6bcb4c75e1d4bccc5e395de1c872ab7ef7259de090d5e7a09804e4603",
        "21e3301596b9ce4977bdb8391de5ed7a"),
    "add stokes_phillips_fail": (
        "119a1ae855fbf80284792a4d8a6e59c6530154495775316409d0acb7443e4a62",
        "954a0325b7db62fc388bf80c02fabe7c"),
    "add stokes_exponential_zero": (
        "b2cb7a9f629b87660c8e31c274e94ac9f3e7e8d7c0f701293cda262a51fe9610",
        "4f9f6e6e1232c3c10b85fc94d0e5dbd6"),
    "add stokes_exponential_fail": (
        "7a4dbe61280c3c75b80742cfb9690e53ecbabc3c7f0fb48929b207b3ecf30a63",
        "0c9bffd2ce06e94b644728378462a0b2"),
    "add stokes_monochromatic_zero": (
        "2cd550dfcf58b2898971a25a3ae61733ae4d56189f5a230fd1a24bc459a65ad2",
        "d720b024d32ceebd986a8878f35e9bbb"),
    "add stokes_monochromatic_fail": (
        "cdc61833d965c55dbdf24860c4d58f7d845311cf8a641c5230dd1ca67941a83d",
        "9e6424fb0686b0c3d4a6509e8ecf4d50"),
    "add stokes_surface_zero": (
        "e56a2d9973fc1d6fa4f1b112625905ac85b57bbc9e248bd388ff0c43d2d3a87e",
        "8982a6a9f5ba8d64752327dd9367b7f9"),
    "add stokes_surface_fail": (
        "0a339f2e9283a2555d21e824ebbb0936ef3cf2e2d43777a942bd92823bc4ef8d",
        "e38e8f666217d6bb57f59ff9442418cd"),
    "add stokes_wind_fraction": (
        "8aa940d199955a38913d1fd1e9a9b262e1361ab7f66cf0962af989ad8f2582c6",
        "7bdfd1e1b0415061fb12579a18425171"),
    "post post_draw2": (
        "f5245ebd076d176212bda5329010b60166b9a79cc2965b3c0138e92cf621c96f",
        "b3a7bae3d08cfd23117ae79bfb387953"),
    "update update_all": (
        "5667da7f69fa7d6b36db887991e3ef5e420fcee2406a8efbd4ae2198b63eacbb",
        "8a9b980620e661b50c46e8e3f61550c4"),
    "update update_all_geo_layers": (
        "ed737340d1020e7fcb44c3fea311bfd2268219dc6852292ccfb4379bc19a56a2",
        "6bba36c6f2c2138b102a9d413443b6d2"),
    "post post_flag": (
        "3d030206eb892a36c05cee70e75d08a6292171a90fc337a5d7311d83895e2add",
        "6edc959cbbc596e34a7cdf2c1b1e5894"),
    "resolve resolve_book_flag": (
        "0311d73127ee08400429ddb8f1436b8842e282fd9b7cff37fa996bc4ffa78a0e",
        "a716aa7317aa350298adcce2fcdbfcea"),
    "post post_ice": (
        "aa4f8687f2557013d7798ebf69c3359a47397bd694a8caeff81b863afb6abed1",
        "1888ed1c853d5e76256f9f66fc5afb35"),
    "resolve resolve_ice_thick": (
        "7ad91fc7411f5cc3721126875ef3834b24b5ea6e762d93e63783c71ba9071ee3",
        "ca187036b75e8c78dc29ea6985872139"),
    "init init_frozen_in": (
        "2d3b9ee428db5c1a81a727bbf4ba679cbd9da110aa91b71d53afa3ec389c8d6d",
        "af39c903fbd73689a5101d7689c3b6fd"),
    "post post_retire": (
        "d3004718fe53b27306ed8a65d10a59c67ce6002f084afcbd32a33da23494200a",
        "0ddac9b0279ee3e7635fdc96e88173e9"),
    "resolve resolve_reasons": (
        "e4ce7809451b92bc2f9afe169ca12d10eb1029774c24ec6bf57b5221812c8069",
        "7fb6515d288ae2ba1112194de428b95b"),
    "lock lock_frozen": (
        "25be8ff0db1a59dba05a2720de15959dd6e2684cbca9379a44bc196991152fd2",
        "78e23be265f9c4b102308b5fe38abc30"),
}


def identity_drivers():
    """``name -> (sha256 of the source, fingerprint)`` of every driver of the configurations of
    ``tests/test_physics_ast.py`` (every built-in module) and of the test modules whose kernels
    write properties, resolve and lock."""
    from kelp.engine.preflight import _render
    from tests import _lock_probe, _resolve_probe, _update_probe
    from tests.test_physics_ast import _configured_modules
    modules = [m for _physics, m in _configured_modules()]
    modules += [_update_probe.UpdateProbe.parse_config({}),
                _update_probe.UpdateProbe.parse_config({"phase_dtype": "float64", "geo": True,
                                                        "layers": True}),
                _resolve_probe.make_probe(flag=True).parse_config({}),
                _resolve_probe.make_ice_probe(post=True, thick=True).parse_config({}),
                _resolve_probe.make_reason_probe().parse_config({}),
                _lock_probe.LockProbe.parse_config({})]
    seen = {}
    for m in modules:
        for hook, kind in _KINDS.items():
            kernels = [bind_kernel(k, m.module_id) for k in m.kernels() if k.hook == hook]
            groups = [[k] for k in kernels] if kind in ("add", "lock") else [kernels]
            for group in (g for g in groups if g):
                field = kind == "lock" and group[0].spec.vel_lock_kind == "field"
                source, fp, _layout, _ = _render(tuple(group), hook,
                                                 "field_lock" if field else kind,
                                                 tuple(m.properties()))
                functions = list(dict.fromkeys(k.spec.function.__name__ for k in group))
                texts = seen.setdefault(f"{kind} {'+'.join(functions)}", [])
                entry = (hashlib.sha256(source.encode("utf-8")).hexdigest(), fp)
                if entry not in texts:
                    texts.append(entry)
    return {name if j == 0 else f"{name}#{j + 1}": entry
            for name, texts in seen.items() for j, entry in enumerate(texts)}


def test_existing_drivers_unchanged(monkeypatch):
    """Every driver that stores no ``int64`` keeps its source.  Its fingerprint (its file name)
    changed with the root ``rint``, which every fingerprint walks: without that root it is the
    one it had, with it another.

    Mutant: the flag arrays rendered in every post_step driver -> red (other sources)."""
    import llvmlite
    now = {k: v for k, v in identity_drivers().items() if k in IDENTITY}  # later modules: none
    assert {k: v[0] for k, v in now.items()} == {k: v[0] for k, v in IDENTITY.items()}
    roots = ops_numba.fingerprint_roots
    monkeypatch.setattr(ops_numba, "fingerprint_roots", lambda: tuple(
        fn for fn in roots() if fn is not ops_numba._OVERLOADS["rint"]))
    before = {k: v for k, v in identity_drivers().items() if k in IDENTITY}
    assert all(now[k][1] != before[k][1] for k in now)
    versions = (sys.version, numba.__version__, llvmlite.__version__, np.__version__)
    if versions == _VERSIONS and not numba.config.DISABLE_JIT:
        assert before == IDENTITY


# ---------------------------------------------------------------------------
# 7-8, 12. init_particles
# ---------------------------------------------------------------------------

def _init_step(tmp_path, settings, extra=(), **kw):
    """An ``InitStep`` of the probe's init kernels after the bound kernels ``extra``."""
    from kelp.engine.column import InitStep
    module, kernels = _bound(settings)
    kernels = tuple(extra) + kernels
    layout = hd.layout_of(kernels, "init_particles")
    plan = SimpleNamespace(init=(None, None, layout, kernels))
    return InitStep(plan, tmp_path, seed_columns={}, constants=_consts(layout, module), seeds=(),
                    **kw)


def _init_state(n, **extras):
    from kelp.core.particles import make_state
    state = make_state(np.full(n, 5.0), np.full(n, 5.0), np.full(n, 30.0))
    return state.replace(extras=type(state.extras)(extras))


def _init_run(step, state, mask, *, g=0, particle_offset=0):
    return step.run(state, np.asarray(mask, dtype=bool), g=g, t=0.0, dt=60.0, time_dir=1.0,
                    real_id=0, particle_offset=particle_offset)


def test_init_int64_host_check(sandbox, tmp_path):
    """An ``init_particles`` kernel that returns 2.5 for the ``int64`` property of particle 3:
    the step stops with the same message (the value 2.5, the release step), directly and in a
    configured run; the init driver is that of the same kernel with a float64 property.

    Mutants: the output stored without the check -> red (no error); the cast before the check
    -> red (2 stored); ``module_of`` not passed by ``make_steps`` -> red (``modules.101``)."""
    settings = {"hook": "init_particles", "value": 2.0, "bad_pids": [1003]}
    step = _init_step(tmp_path / "drivers", settings, module_of={101: "int64_probe"})
    state = _init_state(5, qn=np.zeros(5, dtype=np.int64))
    with pytest.raises(ValueError) as err:
        _init_run(step, state, np.ones(5), g=6, particle_offset=1000)
    assert str(err.value) == _message(2.5, kernel="probe_init", pid=1003, step=6)
    path = _config(tmp_path, settings, offset=1000)
    with pytest.raises(ValueError) as err:
        _run(path)
    assert str(err.value) == _message(2.5, kernel="probe_init", pid=1003, step=0)
    sources = []
    for dtype in ("int64", "float64"):
        module, kernels = _bound({**settings, "dtype": dtype})
        layout = hd.layout_of(kernels, "init_particles", properties=module.properties())
        sources.append(hd.render_init_driver(kernels, layout))
    assert sources[0] == sources[1] == step.driver.source and "bad_" not in sources[0]


@pytest.mark.parametrize("value", [2.5, 2.0 ** 53 + 2.0, -(2.0 ** 53 + 2.0), math.inf,
                                   -math.inf, math.nan],
                         ids=["half", "above", "below", "inf", "-inf", "nan"])
def test_init_int64_refused_values(tmp_path, value):
    """The init step refuses a value that is not integral, beyond ``2**53`` or not finite.

    Mutant: the bound dropped from ``int64_refused`` -> red (+-(2**53 + 2), the infinities)."""
    step = _init_step(tmp_path, {"hook": "init_particles", "value": value},
                      module_of={101: "int64_probe"})
    with pytest.raises(ValueError) as err:
        _init_run(step, _init_state(3, qn=np.zeros(3, dtype=np.int64)), np.ones(3))
    assert str(err.value) == _message(value, kernel="probe_init", pid=0, step=0)


def test_init_int64_cast_and_unmasked(tmp_path):
    """The init step on a mask of the slots 0 and 2: ``qn`` is cast to ``int64`` there, the
    slot 1 (not released) keeps, unchecked, a value float64 cannot hold, and the input state's
    array is unchanged.

    Mutants: the whole float64 output cast -> red (slot 1 rounded); the check over every slot
    -> red (slot 1 refused); the property written in place -> red."""
    big = TWO53 + 3             # not a float64
    qn = np.array([1, big, 3, 4], dtype=np.int64)
    step = _init_step(tmp_path, {"hook": "init_particles", "value": -8.0})
    state = _init_state(4, qn=qn)
    got = _init_run(step, state, [1, 0, 1, 0]).extras["qn"]
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, [-8, big, -8, 4])
    np.testing.assert_array_equal(state.extras["qn"], [1, big, 3, 4])
    assert state.extras["qn"] is qn


def test_init_int64_smallest_slot_two_outputs(tmp_path):
    """Two ``int64`` init outputs, ``qa`` refused at slot 7 and ``qb`` at slot 2: the message
    names ``qb`` and slot 2; both at slot 5: the first output, ``qa``.

    Mutant: the first property with a refused value reported -> red (``qa`` at slot 7)."""
    for bad, (prop, kernel, pid) in (([7, 2], ("qb", "probe_init_b", 2)),
                                     ([5, 5], ("qa", "probe_init_a", 5))):
        step = _init_step(tmp_path, {"hook": "init_particles", "form": "two", "value": 1.0,
                                     "bad_pids": bad})
        zeros = np.zeros(9, dtype=np.int64)
        with pytest.raises(ValueError) as err:
            _init_run(step, _init_state(9, qa=zeros, qb=zeros), np.ones(9))
        assert str(err.value) == _message(1.5, kernel=kernel, pid=pid, step=0, prop=prop,
                                          module="101")


def test_flags_smallest_slot_over_properties():
    """``check_int64_flags`` over two properties: the smallest flagged slot over both, at a tie
    the first property; no flag, no error.

    Mutant: the first property with a flag reported -> red."""
    _module, (ka, kb) = _bound({"hook": "init_particles", "form": "two"})
    kernels = {"qa": ka, "qb": kb}
    x = np.arange(9) + 0.25

    def check(a, b):
        flags = np.zeros((2, 9), dtype=np.uint8)
        flags[0, a] = flags[1, b] = 1
        hd.check_int64_flags(kernels, ("qa", "qb"), flags, (x, -x), pid_offset=10, g=3,
                             module_of={101: "m"})
    check([], [])
    for a, b, want in (([7], [2, 8], _message(-2.25, kernel="probe_init_b", pid=12, step=3,
                                              prop="qb", module="m")),
                       ([4], [4], _message(4.25, kernel="probe_init_a", pid=14, step=3, prop="qa",
                                           module="m"))):
        with pytest.raises(ValueError) as err:
            check(a, b)
        assert str(err.value) == want


# ---------------------------------------------------------------------------
# 9. one kernel gives the initial status
# ---------------------------------------------------------------------------

def _f_start(pid):
    return 0.5


def _status_module(outputs):
    """A module that writes ``status.initial`` with one init kernel per entry of ``outputs``."""
    from tests import _physics_initial as phys
    from tests._module_probe import make_module
    functions = {("status", "reason"): (phys.init_frozen, phys.init_landfast)}
    kernels, used = [], 0
    for out in outputs:
        if out[:2] == ("status", "reason"):
            function = functions[out[:2]][used]
            used += 1
            kernels.append(KernelSpec("init_particles", function, ("g",), out))
        else:
            function = {"qf": _f_start, "qn": probe.probe_init, "qi": _f_start}[out[0]]
            kernels.append(KernelSpec("init_particles", function, ("pid",), out))
    cls = make_module("starts", 107, writes=("status.initial",), kernels=kernels, props=(
        PropertySpec("qf", "float64", to_write=False), PropertySpec("qn", "int64", to_write=False),
        PropertySpec("qi", "int32", to_write=False)))
    cls.initial_pairs = lambda self: ((6, 11),)
    return cls


def _resolve(monkeypatch, tmp_path, cls):
    from kelp.core.config import load_config
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(cls)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    path = cr.config(tmp_path / "run", mesh, data, modules={cls.name: {}})
    return registry.resolve_config(load_config(str(path)))


PAIR = ("status", "reason")
ONE_PAIR = ("modules.starts: a module that writes status.initial has exactly one init_particles "
            "kernel with the outputs (status, reason[, property]); found ")


@pytest.mark.parametrize("outputs, found", [([PAIR, PAIR], 2), ([PAIR, PAIR + ("qn",)], 2),
                                            ([("qf",), ("qn",)], 0)],
                         ids=["two", "two_one_with_property", "none"])
def test_status_initial_rule_refused(sandbox, tmp_path, outputs, found):
    """A module that writes ``status.initial`` with two kernels that give the pair, or none, is
    refused at resolution with their number.

    Mutant: only the missing kernel refused -> red (two accepted here)."""
    with pytest.raises(ValueError) as err:
        _resolve(sandbox, tmp_path, _status_module(outputs))
    assert str(err.value).endswith(ONE_PAIR + str(found))


@pytest.mark.parametrize("outputs", [
    [PAIR], [PAIR, ("qf",), ("qn",)], [("qn",), PAIR + ("qf",)], [PAIR + ("qn",), ("qf",)],
], ids=["pair", "pair_float_int", "int_pair_float", "pair_int_float"])
def test_status_initial_rule_accepted(sandbox, tmp_path, outputs):
    """One kernel that gives the pair (alone or with a float64 or ``int64`` property), and any
    number that each write one float64 or ``int64`` property, resolve as declared.

    Mutant: every init kernel of such a module required to give the pair -> red."""
    got = _resolve(sandbox, tmp_path, _status_module(outputs))
    assert got.initial == ((6, 11),)
    assert [tuple(k.outputs) for k in got.modules[0].kernels] == [tuple(o) for o in outputs]


def test_two_int64_writers_of_one_hook_refused(sandbox, tmp_path):
    """Two ``post_step`` kernels that write the same ``int64`` property are refused at
    resolution, naming the module, the hook, the property and both kernels.  (The other write
    hooks allow one kernel per module.)

    Mutant: no refusal -> red."""
    from kelp.core.config import load_config
    path = _config(tmp_path, {"form": "twice", "hook": "post_step"})
    with pytest.raises(ValueError) as err:
        registry.resolve_config(load_config(str(path)))
    assert str(err.value) == (
        "modules.int64_probe: two post_step kernels write the int64 property qn (probe_post, "
        "probe_post_second); valid: one kernel per int64 property and hook")


def test_two_float_writers_of_one_hook_accepted(sandbox, tmp_path):
    """The same two kernels writing a float property resolve.

    Mutant: the refusal for every dtype -> red."""
    from kelp.core.config import load_config
    path = _config(tmp_path, {"form": "twice", "hook": "post_step", "dtype": "float64"})
    got = registry.resolve_config(load_config(str(path)))
    assert len(got.modules[0].kernels) == 2


def test_init_output_int32_refused(sandbox, tmp_path):
    """An init kernel writes no ``int32`` property.

    Mutant: the init outputs checked against every kernel dtype -> red (accepted)."""
    with pytest.raises(ValueError, match="output 'qi' is not a float64 or int64 property of the module starts; "
                                         "valid: qf, qn"):
        _resolve(sandbox, tmp_path, _status_module([PAIR, ("qi",)]))


def test_status_and_int64_in_one_activation(tmp_path):
    """The status kernel and an ``int64`` property kernel in one init step: the released
    particle becomes ``(SURFACED, FROZEN_IN)`` at the surface with its ``int64`` value; the
    other keeps status, depth and value."""
    from tests import _physics_initial as phys
    pair = bind_kernel(KernelSpec("init_particles", phys.init_frozen, ("g",), PAIR), 101)
    step = _init_step(tmp_path, {"hook": "init_particles", "value": 2.0 ** 53}, extra=(pair,),
                      z_top=0.0, initial=((6, 11),), writer="int64_probe")
    state = _init_state(2, qn=np.array([3, 4], dtype=np.int64))
    got = _init_run(step, state, [1, 0])
    np.testing.assert_array_equal(got.extras["qn"], [TWO53, 4])
    np.testing.assert_array_equal(got.status, [6, 1])
    np.testing.assert_array_equal(got.z, [0.0, 30.0])


# ---------------------------------------------------------------------------
# 10-11. the static checks
# ---------------------------------------------------------------------------

def test_rule3_int64_outputs():
    """The kernel rules' integer-output check for ``int64``: ``2**53`` accepted, ``2**53 + 2``
    and 2.5 refused; the output positions cover ``init_particles`` and ``post_resolve``
    kernels.

    Mutant: the range of the dtype taken instead of ``2**53`` -> red."""
    from tests.test_physics_ast import check_integer_outputs, integer_output_positions
    for settings, positions in (({"hook": "init_particles"}, {0: "int64"}),
                                ({"hook": "post_resolve"}, {0: "int64"}),
                                ({"hook": "post_step"}, {2: "int64"})):
        module = Int64Probe.parse_config(settings)
        spec = module.kernels()[0]
        assert integer_output_positions(spec, module.properties()) == positions
        for value in (2.0 ** 53, -(2.0 ** 53)):
            check_integer_outputs(spec.function, [(0, value, -1.0, -1.0)], positions)
        with pytest.raises(AssertionError, match=re.escape("outside [-9007199254740992, "
                                                           "9007199254740992]")):
            check_integer_outputs(spec.function, [(0, 2.0 ** 53 + 2.0, -1.0, -1.0)], positions)
        with pytest.raises(AssertionError, match="is not integral"):
            check_integer_outputs(spec.function, [(0, 2.0, 0.0, -1.0)], positions)
    for value in (TWO53, -TWO53, np.int64(TWO53)):
        check_integer_outputs(lambda v: v, [(value,)], {0: "int64"})
    for value in (TWO53 + 1, -TWO53 - 1, np.int64(TWO53 + 1)):
        with pytest.raises(AssertionError, match="outside"):
            check_integer_outputs(lambda v: v, [(value,)], {0: "int64"})


def test_layout_accepts_int64_write():
    """A post_step layout that writes ``("qn", "int64")`` renders, with one flag and one value
    array; ``int16`` is refused listing the dtypes.

    Mutant: the layout checked against the plain casts alone -> red (``int64`` refused)."""
    module, kernels = _bound({"hook": "post_step"})
    layout = hd.layout_of(kernels, "post_step", properties=module.properties())
    assert layout.written == (("qn", "int64"),)
    source = hd.render_post_driver(kernels, layout)
    assert "w_0, bad_0, badx_0):" in source and "w_0[i] = np.int64(v_0)" in source
    short = hd.HookLayout(particle=layout.particle, constants=layout.constants,
                          written=(("qn", "int16"),))
    with pytest.raises(ValueError, match="a dtype of float64, float32, int32, int8, uint8, "
                                         "int64$"):
        hd.render_post_driver(kernels, short)
