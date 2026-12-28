"""Module properties in the trajectory output, through every consumer of a store.

A written module property (``w_sink`` of ``modules.buoyancy``) is a record
variable of every file a configured run writes, from the file's creation on.
Here it goes through the consumers of the store:

* a run cut by ``kelp run --resume --stop-every`` (also between records, and a
  NetCDF store holding records past its checkpoint) equals the uncut run byte
  for byte, ``w_sink`` included; a leg that writes no record leaves the
  variable in the store;
* a resumed store without the variable is refused before any byte of it changes,
  also when it holds records past its checkpoint;
* shards from ``utils/split_seeds.py`` merged by ``utils/concat_trajectories.py``
  equal the unsharded run, in float64 and float32, also with a shard whose
  particles are never released;
* ``numerics.output_float32`` writes ``numpy.float32`` of each float64 value;
* thinned trajectories (``statistics.trajectories``) hold the full run's rows of
  their particles;
* each realization of ``time.num_runs: 2`` writes its own values.

The runs use the reduced microplastics case of ``tests/test_buoyancy_runs.py``
(a flat 50 m column with Nordam's ``A_z`` on 1 m interfaces, 400 particles,
``w_sink`` drawn from a normal source per particle, ``clamp_alive`` /
``to_settled``), written into ``tmp_path``; each run writes its drivers beside
its output.  Each test names in its docstring the mutant of the source that
turns it red.
"""
from __future__ import annotations

import copy
import shutil
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests._info_refusal import refusal
from tests import _column_mesh as cm
from tests import _column_runs as cr
from tests import _resume_helpers as rh
from tests._bitwise import assert_bitwise
from tests.test_buoyancy_runs import (P_TIER, SEED_TIER, STEPS_TIER, _modules, _nordam,
                                      _tier_seeds)

REPO = Path(__file__).resolve().parents[1]
#: the attributes of buoyancy's ``w_sink`` variable (besides the NaN fill)
W_SINK_ATTRS = {"units": "m s-1", "long_name": "settling velocity, positive down",
                "comment": "per-particle module property", "coordinates": "lat lon z"}
#: the per-record arrays compared row by row
ROW_VARS = ("lon", "lat", "z", "status", "w_sink")


@pytest.fixture(autouse=True)
def _drivers_beside_the_run(monkeypatch):
    """No ``KELP_GENERATED_DIR``: each run writes its drivers into its own folder."""
    monkeypatch.delenv("KELP_GENERATED_DIR", raising=False)


def _case(tmp_path: Path, n_time: int = 2):
    """``(mesh, data)`` of the 50 m column with Nordam's ``A_z`` on 1 m interfaces."""
    return cm.column_files(tmp_path / "data", np.arange(0.0, 50.5, 1.0), n_time=n_time,
                           av=_nordam)


def _config(workdir: Path, case, seeds=None, *, output: str = "out.zarr",
            n_steps: int = STEPS_TIER, numerics=None, time_=None, statistics=None) -> Path:
    """The reduced microplastics run (``tests/test_buoyancy_runs._tier_config``) with the
    given output, step count, numerics, time keys and statistics section."""
    mesh, data = case
    return cm.column_config(workdir, mesh, data, _tier_seeds() if seeds is None else seeds,
                            dt=10.0, n_steps=n_steps,
                            diffusion={"enabled": True, "az_enabled": True, "var_az": "Av",
                                       "seed": SEED_TIER},
                            modules=_modules({"source": "normal", "mean": 5.0e-4, "sd": 1.0e-3},
                                             "clamp_alive", "to_settled"),
                            numerics=numerics, time_=time_, statistics=statistics,
                            output=output)


def _run(cfg: Path) -> None:
    """Run ``cfg`` through ``run_tracking`` (not in resume mode)."""
    from kelp.core.config import load_config
    from kelp.tracking import run_tracking
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run_tracking(load_config(str(cfg)))


def _legs(cfg: Path, stop_every: int) -> list:
    """``kelp run --resume --stop-every N`` until the run completes; the exit codes."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    rcs = []
    for _ in range(STEPS_TIER + 2):
        rcs.append(main(["run", str(cfg), "--resume", "--stop-every", str(stop_every)]))
        if rcs[-1] != EXIT_BUDGET:
            break
    assert rcs[-1] == 0 and set(rcs[:-1]) <= {EXIT_BUDGET}, rcs
    return rcs


def _load(path: Path) -> dict:
    from kelp.writers import load_trajectories
    return {k: (np.asarray(v) if v is not None else None)
            for k, v in load_trajectories(str(path)).items()}


def _vars(path: Path) -> dict:
    """``{name: (attrs, raw array, dims)}`` of a store."""
    return rh.read_store(path)[1]


def _w_sink_attrs(v: dict) -> dict:
    """The attributes of ``w_sink`` in ``_vars`` output, without NetCDF's ``_FillValue``
    (checked to be NaN)."""
    attrs = dict(v["w_sink"][0])
    fill = attrs.pop("_FillValue", None)
    if fill is not None:
        _kind, dtype, hexbytes = fill
        assert np.isnan(np.frombuffer(bytes.fromhex(hexbytes), dtype=dtype)[0]), fill
    return attrs


def _assert_w_sink_follows_lon(t: dict, label: str) -> None:
    """``w_sink`` present, NaN exactly where ``lon`` is NaN, with finite values."""
    assert t.get("w_sink") is not None, f"{label}: no w_sink"
    np.testing.assert_array_equal(np.isnan(t["w_sink"]), np.isnan(t["lon"]), err_msg=label)
    assert np.isfinite(t["w_sink"]).any(), label


# ---------------------------------------------------------------------------
# 1. legs cut by --stop-every equal the uncut run
# ---------------------------------------------------------------------------

STOP_CASES = [(".nc", 1, 10), (".zarr", 1, 10), (".nc", 2, 3), (".zarr", 2, 3)]


@pytest.mark.parametrize("ext, output_freq, stop_every", STOP_CASES,
                         ids=[f"{e[1:]}-freq{f}-stop{s}" for e, f, s in STOP_CASES])
def test_stop_every_equals_the_uncut_run(ext, output_freq, stop_every, tmp_path):
    """The run cut by ``kelp run --resume --stop-every N`` equals the uncut run byte
    for byte (every variable and attribute but the run record), ``w_sink`` included and
    equal to each particle's restart value wherever ``lon`` is finite.  With
    ``output_freq: 2`` and ``--stop-every 3`` the stop is not a multiple of the record
    interval, so some legs end between two records of the store.  For the NetCDF store
    cut after step 10, that checkpoint (11 records) is put back on the finished store
    (20 records) and the run resumed: the copy that truncates the store to 11 records
    keeps ``w_sink``, and the result equals the uncut run again.

    Mutants: ``reopen`` leaves the property names out of ``_sampled_names`` -> red
    (the resumed leg is refused: the store holds records and, for the writer, no
    ``w_sink``); the truncating copy leaves out the record variables outside the schema
    -> red (``KeyError: 'w_sink'`` at the resumed leg's first record)."""
    from kelp.cli.main import main
    case = _case(tmp_path)
    num = {"output_freq": output_freq}
    whole = cr.run(_config(tmp_path / "whole", case, output=f"out{ext}", numerics=num))
    cfg = _config(tmp_path / "legs", case, output=f"out{ext}", numerics=num)
    rcs = _legs(cfg, stop_every)
    assert len(rcs) == -(-STEPS_TIER // stop_every), rcs
    traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",),
                             label="stop-every")
    t = _load(traj)
    assert t["lon"].shape == (P_TIER, STEPS_TIER // output_freq), t["lon"].shape
    _assert_w_sink_follows_lon(t, "legs")
    want = cr.restart_arrays(restart)["extra_w_sink"]
    fin = np.isfinite(t["w_sink"])
    assert_bitwise(t["w_sink"][fin], np.broadcast_to(want[:, None], fin.shape)[fin],
                   "w_sink vs restart")
    assert _w_sink_attrs(_vars(traj)) == W_SINK_ATTRS

    if ext == ".nc" and stop_every == 10:
        # the same legs again, keeping the step-10 checkpoint; then that checkpoint on
        # the finished store: the resumed leg truncates 20 records to 11 and continues
        again = tmp_path / "again"
        cfg = _config(again, case, output=f"out{ext}", numerics=num)
        assert main(["run", str(cfg), "--resume", "--stop-every", "10"]) != 0
        saved = tmp_path / "restart_at_10.nc"
        shutil.copy2(rh._discover_outputs(again)[2], saved)
        assert main(["run", str(cfg), "--resume"]) == 0
        traj2, _s, restart2 = rh._discover_outputs(again)
        assert _load(traj2)["lon"].shape[1] == STEPS_TIER
        shutil.copy2(saved, restart2)
        assert main(["run", str(cfg), "--resume"]) == 0
        rh.assert_stores_bitwise(traj2, whole["traj"], skip_attrs=("kelp_run_record",),
                                 label="truncated")


# ---------------------------------------------------------------------------
# 2. a leg that writes no record
# ---------------------------------------------------------------------------

def test_leg_without_a_record(tmp_path):
    """``numerics.output_freq: 4``, 8 steps, ``--stop-every 2``: the first leg (steps 0
    and 1) writes no record, and its store already holds ``w_sink`` with its attributes
    and 0 records; the four legs together equal the uncut run byte for byte.

    Mutant: ``declare_properties`` only when the call writes a record (called before the
    first ``append`` instead of with ``declare_velocity``) -> red (the first leg's store
    has no ``w_sink``)."""
    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    case = _case(tmp_path)
    num = {"output_freq": 4}
    whole = cr.run(_config(tmp_path / "whole", case, n_steps=8, numerics=num))
    cfg = _config(tmp_path / "legs", case, n_steps=8, numerics=num)
    assert main(["run", str(cfg), "--resume", "--stop-every", "2"]) == EXIT_BUDGET
    traj = rh._discover_outputs(tmp_path / "legs")[0]
    first = _vars(traj)
    assert first["lon"][1].shape == (P_TIER, 0), first["lon"][1].shape
    assert "w_sink" in first, sorted(first)
    assert _w_sink_attrs(first) == W_SINK_ATTRS
    assert first["w_sink"][1].shape == (P_TIER, 0)
    for _ in range(4):
        rc = main(["run", str(cfg), "--resume", "--stop-every", "2"])
        if rc == 0:
            break
        assert rc == EXIT_BUDGET
    assert rc == 0
    rh.assert_stores_bitwise(traj, whole["traj"], skip_attrs=("kelp_run_record",),
                             label="legs")
    t = _load(traj)
    assert t["lon"].shape == (P_TIER, 2)
    _assert_w_sink_follows_lon(t, "legs")


# ---------------------------------------------------------------------------
# 3. a resumed store without the variable
# ---------------------------------------------------------------------------

def _unwritten_w_sink(monkeypatch):
    """``Buoyancy.properties`` returning ``w_sink`` with ``to_write=False``."""
    import dataclasses

    from kelp.modules import buoyancy as bu
    real = bu.Buoyancy.properties

    def properties(self):
        return tuple(dataclasses.replace(s, to_write=False) for s in real(self))
    monkeypatch.setattr(bu.Buoyancy, "properties", properties)


REFUSAL_CASES = [(".nc", False), (".zarr", False), (".nc", True), (".zarr", True)]


@pytest.mark.parametrize("ext, past", REFUSAL_CASES,
                         ids=[f"{e[1:]}-{'past' if p else 'at'}-checkpoint"
                              for e, p in REFUSAL_CASES])
def test_resume_of_a_store_without_the_variable_refused(ext, past, tmp_path):
    """The first leg (``--stop-every 10``; with ``past``, ``--stop-every 2`` and a second
    leg ``--stop-every 5`` killed while it publishes its checkpoint, so the store holds
    six records and the checkpoint three) runs with ``w_sink`` not written
    (``Buoyancy.properties`` with ``to_write=False``); the next, with ``w_sink`` written,
    is refused by ``kelp run --resume`` with the message naming the store, the records
    it holds and ``w_sink``; the store keeps its records and its variables, bit for bit
    (the refusal comes before the truncation to the checkpoint's records).

    Mutant: the property names not passed to ``reopen`` -> red with ``past`` (the store
    truncated, ``store 6 -> 3``, before ``declare_properties`` refuses it); without
    ``past`` nothing is truncated and ``declare_properties`` still refuses, the guard
    ``tests/test_property_output_writer.py`` pins for a direct ``reopen``."""
    from unittest.mock import patch

    from kelp.cli.main import main
    from kelp.resume import EXIT_BUDGET
    from kelp.writers import load_restart

    class Killed(Exception):
        pass

    cfg = _config(tmp_path / "legs", _case(tmp_path), output=f"out{ext}")
    with pytest.MonkeyPatch.context() as mp:
        _unwritten_w_sink(mp)
        first = "2" if past else "10"
        assert main(["run", str(cfg), "--resume", "--stop-every", first]) == EXIT_BUDGET
        if past:
            with patch("kelp.writers.write_restart_file", side_effect=Killed):
                with pytest.raises(Killed):
                    main(["run", str(cfg), "--resume", "--stop-every", "5"])
    traj, _stats, restart = rh._discover_outputs(tmp_path / "legs")
    before = _vars(traj)
    assert "w_sink" not in before
    n_store = before["lon"][1].shape[1]
    assert before["lon"][1].shape == (P_TIER, 6 if past else 11)
    assert load_restart(str(restart))["n_records"] == (3 if past else 11)
    want = (f"cannot continue {traj}: the store holds {n_store} records and no variable "
            "'w_sink'; it was written by a run that did not write this property (another "
            "version of KELP, or the property not written); valid: start the run again in "
            "a new output folder")
    with refusal(ValueError) as exc:
        main(["run", str(cfg), "--resume", "--stop-every", "10"])
    after = _vars(traj)
    n_after = after["lon"][1].shape[1]
    assert n_after == n_store, f"store {n_store} -> {n_after}"
    assert str(exc.value) == want
    assert sorted(after) == sorted(before)
    for name in before:
        assert after[name][0] == before[name][0], name
        assert_bitwise(after[name][1], before[name][1], name)


# ---------------------------------------------------------------------------
# 4. shards merged by concat_trajectories
# ---------------------------------------------------------------------------

SHARD_CASES = [("float64", False, False), ("float32", True, False),
               ("float64-late-shard", False, True)]


@pytest.mark.filterwarnings("ignore:delayed release.*never activate:RuntimeWarning")
@pytest.mark.parametrize("float32, late", [c[1:] for c in SHARD_CASES],
                         ids=[c[0] for c in SHARD_CASES])
def test_shards_merge_with_w_sink(float32, late, tmp_path):
    """Two shards from ``utils/split_seeds.py``, each run on its own and merged by
    ``utils/concat_trajectories.py``, equal the unsharded run byte for byte; every shard
    holds ``w_sink`` with its attributes, and the merged ``w_sink`` is float64 or float32
    with ``numerics.output_float32``.  In the late-shard case the second half of the seed
    file is released at 1000 s (seed column 4), after the 200 s run: the second shard's
    particles are never released, its ``w_sink`` and ``lon`` are NaN throughout, and the
    merge still equals the unsharded run.

    Mutant: ``declare_properties`` only when one of the call's particles is released in
    the run -> red (the late shard's ``w_sink`` is created at its first record as a
    sampled field, without the property attributes)."""
    if str(REPO / "utils") not in sys.path:
        sys.path.insert(0, str(REPO / "utils"))
    import concat_trajectories
    import split_seeds
    case = _case(tmp_path)
    seeds = _tier_seeds()
    if late:
        seeds = [(*row, 0.0 if i < P_TIER // 2 else 1000.0) for i, row in enumerate(seeds)]
    num = {"output_float32": bool(float32)}
    whole = cr.run(_config(tmp_path / "whole", case, seeds, numerics=num))
    want_dtype = np.float32 if float32 else np.float64

    shards = tmp_path / "shards"
    shards.mkdir()
    split_seeds.main([str(tmp_path / "whole" / "seeds.dat"), "--shards", "2",
                      "--outdir", str(shards)])
    files = sorted(shards.glob("seeds_shard*.dat"))
    assert len(files) == 2, files
    base = yaml.safe_load((tmp_path / "whole" / "config.yaml").read_text(encoding="utf-8"))
    parts = []
    for k, sfile in enumerate(files):
        sdir = tmp_path / f"shard_{k}"
        sdir.mkdir()
        doc = copy.deepcopy(base)
        doc["data"]["inicloud"] = str(sfile)
        doc["data"]["output_path"] = str(sdir / "out.zarr")
        scfg = sdir / "config.yaml"
        scfg.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
        paths = cr.run(scfg)
        v = _vars(paths["traj"])
        assert _w_sink_attrs(v) == W_SINK_ATTRS, k
        assert v["w_sink"][1].dtype == want_dtype, k
        t = _load(paths["traj"])
        if late and k == 1:
            assert np.isnan(t["lon"]).all() and np.isnan(t["w_sink"]).all()
        else:
            _assert_w_sink_follows_lon(t, f"shard {k}")
        parts.append(paths["traj"])
    merged = tmp_path / "merged.zarr"
    concat_trajectories.main([str(merged), *map(str, parts)])
    rh.assert_stores_bitwise(merged, whole["traj"], skip_attrs=("kelp_run_record", "sharded_from"),
                             label="shards")
    assert _vars(merged)["w_sink"][1].dtype == want_dtype


# ---------------------------------------------------------------------------
# 5. float32 records
# ---------------------------------------------------------------------------

def test_float32_values(tmp_path):
    """The run with ``numerics.output_float32: true`` against the same run without: the
    float32 ``w_sink`` is ``numpy.float32`` of each float64 value bit for bit, NaN where
    NaN; the restart's ``restart_extra_w_sink`` stays float64 and equal.

    Mutant: the property variable created in float64 under ``float32`` -> red (the
    dtype of ``w_sink``)."""
    case = _case(tmp_path)
    late = [(*row, 0.0 if i % 4 else 60.0) for i, row in enumerate(_tier_seeds())]
    r64 = cr.run(_config(tmp_path / "f64", case, late, numerics={"output_float32": False}))
    r32 = cr.run(_config(tmp_path / "f32", case, late, numerics={"output_float32": True}))
    w64 = _vars(r64["traj"])["w_sink"][1]
    w32 = _vars(r32["traj"])["w_sink"][1]
    assert w64.dtype == np.float64 and w32.dtype == np.float32, (w64.dtype, w32.dtype)
    assert np.isnan(w64).any() and np.isfinite(w64).any()
    assert_bitwise(w32, w64.astype(np.float32), "w_sink float32")
    e64 = _vars(r64["restart"])["restart_extra_w_sink"][1]
    e32 = _vars(r32["restart"])["restart_extra_w_sink"][1]
    assert e64.dtype == np.float64 and e32.dtype == np.float64
    assert_bitwise(e32, e64, "restart_extra_w_sink")


# ---------------------------------------------------------------------------
# 6. thinned trajectories
# ---------------------------------------------------------------------------

GRID = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}}


@pytest.mark.parametrize("selection", [{"every_nth": 3}, {"sample": 0.5, "seed": 1}],
                         ids=["every_nth", "sample"])
def test_thinned_trajectories(selection, tmp_path):
    """``statistics.trajectories`` with a ``counts`` item: the thinned store holds
    ``w_sink`` with its attributes, and its rows of ``lon``, ``lat``, ``z``, ``status``
    and ``w_sink`` equal the full run's rows of the selected global ids bit for bit.

    Mutant: the property values not subset with the selection (``traj_sel``) -> red
    (``append`` refuses values of the full particle count)."""
    case = _case(tmp_path)
    full_cfg = _config(tmp_path / "full", case)
    _run(full_cfg)
    section = {"trajectories": selection, "grids": GRID,
               "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
    thin_cfg = _config(tmp_path / "thin", case, statistics=section)
    _run(thin_cfg)
    full = _vars(tmp_path / "full" / "out.zarr")
    thin = _vars(tmp_path / "thin" / "out.zarr")
    ids = np.asarray(thin["trajectory"][1], dtype=np.int64)
    if "every_nth" in selection:
        np.testing.assert_array_equal(ids, np.arange(0, P_TIER, 3))
    else:
        assert 0 < ids.size < P_TIER and (np.diff(ids) > 0).all(), ids
    assert _w_sink_attrs(thin) == W_SINK_ATTRS
    for name in ROW_VARS:
        assert_bitwise(thin[name][1], full[name][1][ids], f"thinned {name}")
    assert np.isfinite(thin["w_sink"][1]).any()


# ---------------------------------------------------------------------------
# 7. two realizations
# ---------------------------------------------------------------------------

def test_each_realization_writes_its_own_values(tmp_path):
    """``time.num_runs: 2``, ``time.run_interval: 1``, a NetCDF output with
    ``numerics.checkpoint_freq: 5``: ``out_r0.nc`` and ``out_r1.nc`` both hold
    ``w_sink`` with the property attributes; in each file the finite values equal that
    file's own checkpointed ``w_sink`` (``load_restart``), and the two realizations'
    values differ (the draws are keyed by the realization).

    Mutant: ``declare_properties`` only for realization 0 -> red (``out_r1.nc``
    gets ``w_sink`` at its first record as a sampled field, without the property
    attributes)."""
    from kelp.writers import load_restart
    cfg = _config(tmp_path / "run", _case(tmp_path, n_time=3), output="out.nc",
                  numerics={"checkpoint_freq": 5}, time_={"num_runs": 2, "run_interval": 1})
    _run(cfg)
    values = []
    for r in (0, 1):
        path = tmp_path / "run" / f"out_r{r}.nc"
        v = _vars(path)
        assert _w_sink_attrs(v) == W_SINK_ATTRS, r
        t = _load(path)
        _assert_w_sink_follows_lon(t, f"realization {r}")
        want = np.asarray(load_restart(str(path))["state"].extras["w_sink"])
        fin = np.isfinite(t["w_sink"])
        assert fin.all(), r
        assert_bitwise(t["w_sink"], np.broadcast_to(want[:, None], fin.shape),
                       f"realization {r}")
        values.append(want)
    assert not np.array_equal(values[0], values[1])
