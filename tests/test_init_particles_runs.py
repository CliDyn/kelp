"""The init pass of the physics modules in configured runs.

A module's ``init_particles`` kernels run once per particle: for the
particles released at the start of a fresh call (the start pass, ``g = 0``)
and in the step that releases a delayed particle (``g`` = its release step),
never again and never for a particle a resumed call reads from its restart.
The runs are the 3-D z-level runs of ``tests/_column_runs.py`` with the
modules ``sinker`` (``draw: true``: its speed a uniform draw keyed by the
release step) and ``echo_column`` (every init input copied into a property)
of ``tests/_module_column.py``.
"""
from __future__ import annotations

import numpy as np
import pytest

from kelp.engine import registry
from tests import _column_runs as cr

#: seeds (lon, lat, depth, release_sec, weight, cluster, column 7): released at
#: steps 0, 0, 1, 3, 4, 4 with ``dt`` 3600 s
SEEDS = [(4.6, 4.8, 20.0, 0.0, 1.0, 0.0, 0.11),
         (5.2, 5.1, 30.0, 0.0, 1.0, 0.0, 0.22),
         (4.9, 5.3, 45.0, 3600.0, 1.0, 0.0, 0.33),
         (5.4, 4.7, 10.0, 10800.0, 1.0, 0.0, 0.44),
         (4.4, 5.5, 60.0, 14400.0, 1.0, 0.0, 0.55),
         (5.6, 5.4, 35.0, 14400.0, 1.0, 0.0, 0.66)]
RELEASE = np.array([0, 0, 1, 3, 4, 4])
SINKER_W = 2.0e-4
SEED = 5
SINKER_ID = 45


@pytest.fixture
def sandbox(monkeypatch):
    """An empty runtime registry and no ``KELP_GENERATED_DIR`` (each driver
    folder is the run's ``kelp_generated`` in ``tmp_path``)."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    return monkeypatch


def _register(*classes):
    for cls in classes:
        registry.register_module(cls)


def _reference_draws(release_g, *, offset=0):
    """The speeds of ``sinker`` with ``draw: true``, from the Python reference of the ops."""
    from kelp.api import ops
    return np.array([SINKER_W * ops.rng_uniform01(SEED, 0, offset + i, int(r),
                                                  ops.comp_code(0, 0, SINKER_ID))
                     for i, r in enumerate(release_g)])


def _config(workdir, mesh, data, *, seeds=SEEDS, modules=None, time_=None, n_steps=6):
    from tests._module_column import ColumnEcho, Sinker  # noqa: F401  (registered by the caller)
    return cr.config(workdir, mesh, data, seeds=seeds, integrator="euler",
                     diffusion={"enabled": False, "seed": SEED},
                     modules=modules or {"sinker": {"w": SINKER_W, "draw": True},
                                         "echo_column": {}},
                     n_steps=n_steps, time_=time_)


def test_init_passes(sandbox, tmp_path):
    """Released at steps 0, 0, 1, 3, 4, 4 over six hourly steps: each
    particle's drawn speed equals the Python reference keyed by its release
    step; ``echo_g`` equals the release step for every particle (the init
    ran in its release step, at the start for step 0), ``echo_release_g``
    too, ``echo_age`` 0 and ``echo_seed_column`` the seed file's column 7.

    Mutants: the release step not passed to the init driver (``release_g``
    0 for every particle) -> red (the speeds of the particles released at
    1, 3 and 4); every alive particle re-initialised each step -> red
    (``echo_g`` = the last step).  (The draw keyed by ``g`` in place of
    ``release_g`` is an equivalent mutant: the init pass runs in the
    release step, so ``g == release_g`` there.)"""
    from tests._module_column import ColumnEcho, Sinker
    _register(Sinker, ColumnEcho)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    paths = cr.run(_config(tmp_path / "run", mesh, data))
    r = cr.restart_arrays(paths["restart"])
    np.testing.assert_array_equal(r["extra_echo_g"], RELEASE.astype(np.float64))
    np.testing.assert_array_equal(r["extra_echo_release_g"], RELEASE.astype(np.float64))
    np.testing.assert_array_equal(r["extra_echo_age"], 0.0)
    np.testing.assert_array_equal(r["extra_echo_pid"], np.arange(len(SEEDS), dtype=np.float64))
    np.testing.assert_array_equal(r["extra_echo_seed_column"], [row[6] for row in SEEDS])
    np.testing.assert_array_equal(r["extra_echo_seed"], float(SEED))
    np.testing.assert_array_equal(r["extra_echo_t"], RELEASE * 3600.0)
    np.testing.assert_array_equal(r["extra_w_col"], _reference_draws(RELEASE))
    # the key matters: the speed keyed by the step 0 differs for the delayed ones
    assert not np.any(_reference_draws(np.zeros(6))[2:] == r["extra_w_col"][2:])


def test_init_passes_resumed(sandbox, tmp_path):
    """The run cut by the wall budget after the steps 2 and 3 (before the
    releases at 3 and 4) and resumed twice equals the uncut run byte for
    byte: the restart (every property, ``echo_g`` included) and the
    trajectory.

    Mutant: the start pass also in a resumed call -> red (``echo_g`` and
    ``echo_t`` of the particles already active become the resumed call's
    start)."""
    from tests import _resume_helpers as rh
    from tests._module_column import ColumnEcho, Sinker
    _register(Sinker, ColumnEcho)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    whole = cr.run(_config(tmp_path / "whole", mesh, data))
    cfg = _config(tmp_path / "cut", mesh, data)
    assert rh.jobs(cfg, [2, 3]) == [75, 75, 0]
    traj, _stats, restart = rh._discover_outputs(tmp_path / "cut")
    cr.assert_same(cr.restart_arrays(restart), cr.restart_arrays(whole["restart"]), "restart")
    cr.assert_same(cr.traj_arrays(traj), cr.traj_arrays(whole["traj"]), "trajectory")


def test_init_pulses_take_the_seed_column(sandbox, tmp_path):
    """``time.n_pulses: 2`` (``pulse_interval`` two steps) with ``sinker``
    reading its speed from column 7 of the seed file: both pulses carry the
    column's values; ``echo_g`` is 0 for the first pulse and 2 for the
    second."""
    from tests._module_column import ColumnEcho, Sinker
    _register(Sinker, ColumnEcho)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    seeds = [row[:3] + (0.0, 1.0, 0.0, row[6]) for row in SEEDS[:3]]
    cfg = _config(tmp_path / "run", mesh, data, seeds=seeds,
                  modules={"sinker": {"seed_column": 7}, "echo_column": {}},
                  time_={"n_pulses": 2, "pulse_interval": 7200.0}, n_steps=4)
    paths = cr.run(cfg)
    r = cr.restart_arrays(paths["restart"])
    column = np.array([row[6] for row in seeds])
    np.testing.assert_array_equal(r["extra_w_col"], np.concatenate([column, column]))
    np.testing.assert_array_equal(r["extra_echo_g"], [0.0] * 3 + [2.0] * 3)


def _seeded_sinker():
    """``sinker`` under another name (id 73) with its own ``seed`` setting."""
    from tests._module_column import Sinker

    class SeededSinker(Sinker):
        name = "seeded_sinker"
        module_id = 73

        @classmethod
        def parse_config(cls, raw):
            raw = dict(raw)
            seed = raw.pop("seed", None)
            inst = super().parse_config(raw)
            inst.seed = seed
            return inst

        def canonical_config(self):
            return {**super().canonical_config(), "seed": self.seed}

        def attributes(self, preflight, run):
            return {}

    return SeededSinker


@pytest.mark.parametrize("own_seed", [0, 31])
def test_module_seed_setting(own_seed, sandbox, tmp_path):
    """A drawing module with its own ``seed`` setting draws with that seed,
    not ``numerics.diffusion.seed`` (99): ``seed: 0`` (a seed that is set,
    though falsy) and ``seed: 31``; the drawn speeds equal the Python
    reference keyed by the module's seed and its id, and differ from the
    speeds of seed 99.

    Mutant: the module's seed ignored (``_module_seed`` gives the diffusion
    seed) -> red."""
    from kelp.api import ops
    _register(_seeded_sinker())
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path / "run", mesh, data, seeds=SEEDS, integrator="euler",
                    diffusion={"enabled": False, "seed": 99},
                    modules={"seeded_sinker": {"w": SINKER_W, "draw": True, "seed": own_seed}},
                    n_steps=6)
    paths = cr.run(cfg)
    r = cr.restart_arrays(paths["restart"])

    def draws(seed):
        return np.array([SINKER_W * ops.rng_uniform01(seed, 0, i, int(g), ops.comp_code(0, 0, 73))
                         for i, g in enumerate(RELEASE)])

    np.testing.assert_array_equal(r["extra_w_col"], draws(own_seed))
    assert not np.any(draws(99) == r["extra_w_col"])


def test_init_time_discrete_backward(sandbox, tmp_path):
    """A discrete backward run (``temporal_interp: false``, ``time_dir: -1``)
    from record 7 (``t_g0`` = 25200 s) with the releases at steps 0, 0, 1,
    3, 4, 4: the ``t`` each init kernel reads is the run clock of the release
    step, ``t_g0 - release_g · dt``; ``echo_g`` and ``echo_time_dir`` as
    given.

    Mutant: the step's start time without the direction (``t_g0 + g · dt``)
    -> red (the particles released after step 0)."""
    from tests._module_column import ColumnEcho, Sinker
    _register(Sinker, ColumnEcho)
    mesh, data = cr.zlevel_case(tmp_path / "data")
    cfg = cr.config(tmp_path / "run", mesh, data, seeds=SEEDS, integrator="euler",
                    temporal_interp=False, diffusion={"enabled": False, "seed": SEED},
                    modules={"sinker": {"w": SINKER_W, "draw": True}, "echo_column": {}},
                    n_steps=6, start=7, mode={"time_dir": -1.0})
    paths = cr.run(cfg)
    r = cr.restart_arrays(paths["restart"])
    np.testing.assert_array_equal(r["extra_echo_g"], RELEASE.astype(np.float64))
    np.testing.assert_array_equal(r["extra_echo_time_dir"], -1.0)
    np.testing.assert_array_equal(r["extra_echo_t"], 25200.0 - RELEASE * 3600.0)
