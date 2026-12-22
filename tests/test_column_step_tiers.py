"""Run-level invariances of the vertical column step and the module init pass.

A run with a drawing ``sinker`` (``draw: true``: each particle's speed a
uniform draw keyed by its id, its release step and the realization), the
``A_z`` kick on and the module's own ``n_sub: 2`` must not depend on how the
run is cut: two particle shards (``utils/split_seeds.py``) merged by
``utils/concat_trajectories.py``, a run stopped by ``--stop-every`` and
resumed, and a run on one Numba thread all equal the uncut run byte for byte.
Two realizations draw differently and share the run's ``kelp_generated/``
folder; a statistics-only run writes its drivers beside its statistics store.

Only synthetic data written into ``tmp_path`` (``tests/_column_runs.py``);
``KELP_GENERATED_DIR`` is unset for every test here, so the drivers go into
the run's folder.  Each test names in its docstring the mutant that turns it
red.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

from kelp.engine import registry
from tests import _column_runs as cr

REPO = Path(__file__).resolve().parents[1]
DT = 3600.0
SEED = 11
SINKER_ID = 45
SINKER_W = 4.0e-3
#: seeds (lon, lat, depth m, release s): released at steps 0, 0, 2, 2, 3, 4, 0, 5
SEEDS = [(4.6, 4.8, 20.0, 0.0), (5.2, 5.1, 30.0, 0.0), (4.9, 5.3, 45.0, 2 * DT),
         (5.4, 4.7, 10.0, 2 * DT), (4.4, 5.5, 60.0, 3 * DT), (5.6, 5.4, 35.0, 4 * DT),
         (5.0, 4.5, 75.0, 0.0), (4.7, 5.0, 80.0, 5 * DT)]
RELEASE = np.array([0, 0, 2, 2, 3, 4, 0, 5])
KICK = {"enabled": True, "az_enabled": True, "az_const": 1.0e-3, "seed": SEED}
MODULES = {"sinker": {"w": SINKER_W, "draw": True, "n_sub": 2, "bottom": "to_settled"}}
N_STEPS = 6
#: global attributes that differ between a merged store and the uncut run by design
SKIP_ATTRS = ("kelp_run_record", "sharded_from")


@pytest.fixture
def sandbox(monkeypatch):
    """``sinker`` and ``echo_column`` registered in an otherwise empty runtime registry; no
    ``KELP_GENERATED_DIR`` (each driver folder is the run's ``kelp_generated``)."""
    from tests._module_column import ColumnEcho, Sinker
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)
    registry.register_module(Sinker)
    registry.register_module(ColumnEcho)
    return monkeypatch


@pytest.fixture
def case(tmp_path):
    """``(mesh, data)`` of the z-level case of ``tests/_column_runs.py``."""
    return cr.zlevel_case(tmp_path / "data")


def _utils():
    utils_dir = str(REPO / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)


def _config(workdir: Path, case, *, seeds=SEEDS, output: str = "out.zarr", time_=None,
            statistics=None, numerics=None, modules=MODULES) -> Path:
    mesh, data = case
    return cr.config(workdir, mesh, data, seeds=seeds, integrator="rk2", diffusion=KICK,
                     modules=modules, n_steps=N_STEPS, output=output, time_=time_,
                     statistics=statistics, numerics=numerics)


def _reference_draws(release_g, *, real_id=0, offset=0):
    """The speeds of ``sinker`` with ``draw: true``, from the Python reference of the ops."""
    from kelp.api import ops
    return np.array([SINKER_W * ops.rng_uniform01(SEED, real_id, offset + i, int(r),
                                                  ops.comp_code(0, 0, SINKER_ID))
                     for i, r in enumerate(release_g)])


def _store_attrs(path: Path) -> dict:
    import zarr
    return dict(zarr.open_group(str(path), mode="r").attrs)


def _column_attrs(attrs: dict) -> dict:
    return {k: v for k, v in attrs.items() if k.startswith(("column_", "sinker_"))}


def _driver_files(root: Path):
    from kelp.backends.numba.driver_gen import FILE_PREFIX
    return sorted(p for p in Path(root).rglob(f"{FILE_PREFIX}*.py"))


def _whole(tmp_path: Path, case, modules=MODULES) -> dict:
    """The uncut run, with the checks that it exercises what the tiers compare:
    every particle released, some settled at the bed, the draws keyed by the
    release step and the column step sub-stepped twice."""
    from kelp.core.particles import ParticleStatus
    paths = cr.run(_config(tmp_path / "whole", case, modules=modules))
    r = cr.restart_arrays(paths["restart"])
    np.testing.assert_array_equal(r["extra_w_col"], _reference_draws(RELEASE))
    assert (r["status"] == int(ParticleStatus.SETTLED)).any(), r["status"]
    assert (r["status"] == int(ParticleStatus.ALIVE)).any(), r["status"]
    attrs = _store_attrs(paths["traj"])
    assert attrs["column_n_sub"] == 2 and attrs["sinker_n_sub"] == 2, _column_attrs(attrs)
    assert int(attrs["random_draws"]) == 1
    return paths


# ---------------------------------------------------------------------------
# Shards, resume and threads: byte for byte the uncut run
# ---------------------------------------------------------------------------


def test_shards_equal_whole(sandbox, case, tmp_path):
    """Two shards of the seed file (``split_seeds.py``, each with its
    ``particle_offset`` header), each run on its own and merged by
    ``concat_trajectories.py``, equal the uncut run byte for byte (every
    array and attribute of the store but the run record and the merge
    note); the two shards carry the same ``column_*`` and ``sinker_*``
    attributes as the uncut run, and each shard's drawn speeds are the uncut
    run's speeds of its particles.

    Mutant: ``pid`` without ``particle_offset`` in the init driver
    (``InitStep.run`` passes ``pid_offset=0``) -> red (the second shard
    draws the speeds of the first shard's particle ids)."""
    _utils()
    import concat_trajectories
    import split_seeds
    import yaml
    from tests import _resume_helpers as rh
    whole = _whole(tmp_path, case)
    whole_attrs = _store_attrs(whole["traj"])
    want = cr.restart_arrays(whole["restart"])["extra_w_col"]

    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards_dir)])
    files = sorted(shards_dir.glob("seeds_shard*.dat"))
    assert len(files) == 2, files
    base = yaml.safe_load((tmp_path / "whole" / "config.yaml").read_text(encoding="utf-8"))
    parts, offset = [], 0
    for k, sfile in enumerate(files):
        sdir = tmp_path / f"shard_{k}"
        sdir.mkdir()
        doc = copy.deepcopy(base)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / "out.zarr")
        scfg = sdir / "config.yaml"
        scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        paths = cr.run(scfg)
        got = cr.restart_arrays(paths["restart"])["extra_w_col"]
        np.testing.assert_array_equal(got, want[offset:offset + got.size],
                                      err_msg=f"shard {k}: the drawn speeds")
        offset += got.size
        attrs = _column_attrs(_store_attrs(paths["traj"]))
        assert attrs and attrs == _column_attrs(whole_attrs), (k, attrs)
        parts.append(paths["traj"])
    assert offset == len(SEEDS)
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole["traj"], skip_attrs=SKIP_ATTRS, label="shards")
    # every shard's drivers in its own run folder, none elsewhere under tmp_path
    for k in range(2):
        assert _driver_files(tmp_path / f"shard_{k}" / "kelp_generated"), k


def test_stop_every_equals_uncut(sandbox, case, tmp_path):
    """``kelp run --resume --stop-every 2`` (legs ending at the steps 2 and
    4, on the steps of the delayed releases 2 and 4) equals the uncut run
    byte for byte: the trajectory store and the final restart, every
    property included; all legs share the run's ``kelp_generated/``.  With
    ``echo_column`` beside ``sinker``, so the restart records the step and
    time of each particle's init pass.

    Mutant: the init pass also in a resumed call (the start pass without its
    ``start_step_i == 0`` guard) -> red (``echo_age`` of the particles
    active at a cut becomes negative: the resumed call inits them again
    with ``g = 0``).  A drawn
    speed alone cannot show that mutant: the draw is keyed by the release
    step, so a second init pass draws the same value."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from tests import _resume_helpers as rh
    modules = {**MODULES, "echo_column": {"seed_column": None}}
    whole = _whole(tmp_path, case, modules=modules)
    cfg = _config(tmp_path / "legs", case, modules=modules)
    rcs = []
    for _ in range(5):
        rcs.append(main(["run", str(cfg), "--resume", "--stop-every", "2"]))
        if rcs[-1] != EXIT_BUDGET:
            break
    assert rcs == [EXIT_BUDGET, EXIT_BUDGET, 0], rcs
    legs = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(legs[0], whole["traj"], skip_attrs=("kelp_run_record",),
                             label="stop-every.trajectory")
    cr.assert_same(cr.restart_arrays(legs[2]), cr.restart_arrays(whole["restart"]),
                   "stop-every.restart")
    assert len(_driver_files(tmp_path / "legs" / "kelp_generated")) == 2
    assert [p.parent.name for p in _driver_files(tmp_path / "legs")] == ["kelp_generated"] * 2


def test_one_thread_equals_four(sandbox, case, tmp_path):
    """The run on one Numba thread equals the run on ``min(4,
    NUMBA_NUM_THREADS)`` threads byte for byte (trajectory store and
    restart): the init and column drivers keep no state across particles,
    so the order in which threads take the particles does not matter.

    An invariance pin: no mutant of a configured run's code makes the
    drivers depend on the thread count without editing generated source."""
    import numba
    from tests import _resume_helpers as rh
    before = numba.get_num_threads()
    out = {}
    try:
        for name, threads in (("t4", 4), ("t1", 1)):
            numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))
            out[name] = cr.run(_config(tmp_path / name, case))
    finally:
        numba.set_num_threads(before)
    rh.assert_stores_bitwise(out["t1"]["traj"], out["t4"]["traj"],
                             skip_attrs=("kelp_run_record",), label="threads.trajectory")
    cr.assert_same(cr.restart_arrays(out["t1"]["restart"]),
                   cr.restart_arrays(out["t4"]["restart"]), "threads.restart")


# ---------------------------------------------------------------------------
# Realizations
# ---------------------------------------------------------------------------


def test_realizations_draw_apart_and_share_the_folder(sandbox, case, tmp_path):
    """``time.num_runs: 2`` (``run_interval: 0``, so the realizations differ
    only by ``real_id``): each realization's drawn speeds equal the Python
    reference with its ``real_id`` and differ from the other's; both stores
    ``out_r0.zarr`` and ``out_r1.zarr`` use the drivers of the one
    ``kelp_generated/`` beside them, and no other folder holds a driver.

    Mutant: ``real_id`` not passed to the init driver (``InitStep.run``
    passes ``real_id=0``) -> red (the second realization draws the first
    one's speeds)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    from kelp.writers import load_restart
    cfg = _config(tmp_path / "run", case, time_={"num_runs": 2, "run_interval": 0},
                  numerics={"checkpoint_freq": N_STEPS})
    run_tracking(load_config(str(cfg)))
    run = tmp_path / "run"
    draws = []
    for real_id in (0, 1):
        store = run / f"out_r{real_id}.zarr"
        assert store.is_dir(), sorted(p.name for p in run.iterdir())
        got = np.asarray(load_restart(str(store))["state"].extras["w_col"])
        np.testing.assert_array_equal(got, _reference_draws(RELEASE, real_id=real_id),
                                      err_msg=f"realization {real_id}")
        draws.append(got)
    assert not np.any(draws[0] == draws[1]), draws
    files = _driver_files(tmp_path)
    assert len(files) == 2 and {p.parent for p in files} == {(run / "kelp_generated").resolve()}, \
        files


# ---------------------------------------------------------------------------
# A statistics-only run: the drivers beside the statistics store
# ---------------------------------------------------------------------------


def test_statistics_only_run_folder(sandbox, case, tmp_path, capsys):
    """A run with ``statistics.trajectories: none``, an empty
    ``data.output_path`` and ``statistics.output_path`` in ``stats/``
    writes its drivers to ``stats/kelp_generated/``, nothing new under
    ``NUMBA_CACHE_DIR/kelp_generated``; ``kelp info`` on the same config,
    before the run, names that folder and creates nothing.

    Mutant: ``run_folder_of`` ignoring the statistics store -> red (no run
    folder: the drivers land in ``NUMBA_CACHE_DIR/kelp_generated``, and
    ``kelp info`` names that folder)."""
    import os

    import yaml
    from kelp.cli.main import main
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    numba_dir = os.environ.get("NUMBA_CACHE_DIR", "")
    if not numba_dir:
        pytest.skip("needs NUMBA_CACHE_DIR (the folder the drivers must not go to)")
    under_numba = Path(numba_dir).resolve() / "kelp_generated"
    numba_before = _driver_files(under_numba) if under_numba.is_dir() else []

    stats_dir = tmp_path / "stats"
    statistics = {"output_path": str(stats_dir / "run_stats.zarr"), "trajectories": "none",
                  "grids": {"g": {"lonlat": {"lon": [4, 6, 0.5], "lat": [4, 6, 0.5]}}},
                  "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    cfg = _config(tmp_path / "cfg", case, statistics=statistics)
    doc = yaml.safe_load(cfg.read_text(encoding="utf-8"))
    doc["data"]["output_path"] = ""
    cfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    folder = (stats_dir / "kelp_generated").resolve()

    capsys.readouterr()
    assert main(["info", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert f"Driver folder:     {folder}" in out, out
    assert not stats_dir.exists() and not folder.exists()

    run_tracking(load_config(str(cfg)))
    assert (stats_dir / "run_stats.zarr").is_dir()
    assert len(_driver_files(folder)) == 2, sorted(stats_dir.rglob("*"))
    assert [p.parent for p in _driver_files(tmp_path)] == [folder] * 2
    after = _driver_files(under_numba) if under_numba.is_dir() else []
    assert after == numba_before, sorted(set(after) - set(numba_before))
