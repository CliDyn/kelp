"""The two sub-step keys of the vertical diffusion, ``numerics.diffusion.az_dt_sub_max``
and ``az_guard_f``, change nothing in a run without the vertical column step.

The keys belong to the vertical column step of physics modules: they bound the
sub-step of the ``A_z`` kick when the column step takes the kick over. A run
without modules has no column step, so the keys must leave it exactly as it is:
the same trajectory and restart files byte for byte, the same run record
(``kelp_run_record``), the same compatibility record of the statistics store and
the same printed text. The run records drop the keys whenever the column step is
not active, so setting them never makes a later ``--resume`` refuse the run.
"""
from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

#: the two keys and the values a run without the column step sets
KEYS = {"az_dt_sub_max": 7.0, "az_guard_f": 0.5}
#: the diffusion block of the run: the constant vertical ``A_z`` kick, no horizontal diffusion
DIFFUSION = {"enabled": True, "az_enabled": True, "az_const": 1.0e-3}
#: a statistics section of one ``counts`` item (its store carries the compatibility record)
STATS = {"grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
         "items": [{"name": "presence", "type": "counts", "grid": "g", "by": ["cell"]}]}
SEEDS = [(4.6, 4.8, 20.0), (5.2, 5.1, 30.0), (4.9, 5.3, 45.0), (5.4, 4.7, 10.0),
         (4.4, 5.5, 60.0), (5.6, 5.4, 35.0)]
#: the elapsed times the mesh loader prints, e.g. ``(0.0s)``
_TIMING = re.compile(r"\(\d+\.\d+s\)")


def _config(workdir: Path, mesh: Path, data: Path, seeds: Path, diffusion: dict) -> Path:
    """The YAML of the 3-D z-level run in ``workdir`` (always the same path)."""
    from tests._gen_golden_stores import _ZMODE, _ZNUM, _yaml3d
    return _yaml3d(workdir, mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
                   seeds=seeds, mode=_ZMODE,
                   numerics={**_ZNUM, "integrator": "rk2", "diffusion": diffusion},
                   time_={"start_time_idx": 0, "n_steps": 6}, statistics=STATS,
                   output="out.nc")


def _run(workdir: Path, cfg: Path, dest: Path, capsys) -> str:
    """Run ``cfg`` through ``kelp run --resume`` (so a standalone restart is written
    beside the statistics store), move the outputs to ``dest`` and return the
    printed text with the elapsed times masked."""
    from tests import _resume_helpers as rh
    capsys.readouterr()
    rh.uncut(cfg)
    out = capsys.readouterr().out
    moved = rh.move_outputs(workdir, dest)
    assert sorted(p.name for p in moved) == ["out.nc", "out_stats.zarr", "out_stats_restart.nc"]
    return _TIMING.sub("(<t>s)", out)


def _run_record(path: Path) -> dict:
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return json.loads(ds.getncattr("kelp_run_record"))


def _compat(store: Path) -> dict:
    import zarr
    return dict(zarr.open_group(str(store), mode="r").attrs)["compat"]


def test_keys_without_the_column_step_change_nothing(tmp_path, monkeypatch, capsys):
    """A 3-D run without modules, with the constant ``A_z`` kick, a statistics
    store of one ``counts`` item and a standalone restart, run once without and
    once with ``az_dt_sub_max: 7.0`` and ``az_guard_f: 0.5``: the run record,
    the statistics compatibility record and the printed text are the same,
    neither record names the keys, and the trajectory and restart files are
    equal byte for byte.

    Both runs use the same inputs (one mesh, data and seed file, so the
    ``data_stat`` section of the records agrees), the same configuration path
    and the same output paths (the outputs of the first run are moved away
    before the second), and the statistics store's ``store_uuid`` is fixed so
    the restarts can be compared byte for byte.

    Mutant: ``run_sections`` not stripping the two keys when the column step
    is not active -> red (the run record and the compatibility record carry
    ``"az_dt_sub_max": 7.0`` against ``null``). Stood in for by the two keys
    added to ``DiffusionConfig`` as fields, with no strip anywhere.
    """
    import kelp.statistics.store as store
    from tests._gen_golden_stores import _assert_kicked, _deep, _seed_text, _traj, _zlevel_files

    monkeypatch.setattr(store, "_uuid", SimpleNamespace(uuid4=lambda: uuid.UUID(int=1)))
    mesh, data = _zlevel_files(tmp_path, depth=_deep, eta=[0.0] * 8, n_time=8)
    seeds = tmp_path / "seeds.dat"
    seeds.write_text(_seed_text(SEEDS))

    cfg = _config(tmp_path, mesh, data, seeds, DIFFUSION)
    text_plain = _run(tmp_path, cfg, tmp_path / "plain", capsys)
    cfg_keyed = _config(tmp_path, mesh, data, seeds, {**DIFFUSION, **KEYS})
    assert cfg_keyed == cfg
    assert yaml.safe_load(cfg.read_text())["numerics"]["diffusion"] == {**DIFFUSION, **KEYS}
    text_keyed = _run(tmp_path, cfg, tmp_path / "keyed", capsys)

    plain, keyed = tmp_path / "plain", tmp_path / "keyed"
    _assert_kicked(_traj(plain / "out.nc"), "the A_z kick of the run")

    record = _run_record(plain / "out.nc")
    assert _run_record(keyed / "out.nc") == record
    compat = _compat(plain / "out_stats.zarr")
    assert _compat(keyed / "out_stats.zarr") == compat
    for name, text in (("run record", json.dumps(record)), ("compatibility record", json.dumps(compat))):
        for key in KEYS:
            assert key not in text, (name, key)

    assert text_keyed == text_plain
    assert "Az=const 0.001" in text_plain

    for name in ("out.nc", "out_stats_restart.nc"):
        a, b = (plain / name).read_bytes(), (keyed / name).read_bytes()
        first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        assert a == b, (name, len(a), len(b), first)


# ---------------------------------------------------------------------------
# the keys' type, and the records of a run whose column step is active
# ---------------------------------------------------------------------------

#: the canonical JSON of the run record writes each set key as this number
_RECORD_TEXT = {"az_dt_sub_max": '"az_dt_sub_max":5.0', "az_guard_f": '"az_guard_f":0.5'}
#: the value of the record check, per key, as a NumPy float32
_RECORD_VALUE = {"az_dt_sub_max": 5.0, "az_guard_f": 0.5}


@pytest.fixture
def sinker(monkeypatch):
    """A registry with only the test module ``sinker`` (``tests._module_column.Sinker``); restored after
    the test."""
    from kelp.engine import registry
    from tests._module_column import Sinker
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Sinker)
    return Sinker


def _resolve_yaml(tmp_path: Path, diffusion: dict, *, modules=None, three_d: bool = True) -> Path:
    """A configuration file with only what ``load_config`` needs."""
    doc = {"mode": {"Fdrift2D": not three_d, "Fdrift3D": three_d, "time_dir": 1.0},
           "mesh": {"type": "fesom2"}, "numerics": {"integrator": "euler", "diffusion": diffusion},
           "data": {}, "time": {}}
    if modules is not None:
        doc["modules"] = modules
    path = tmp_path / "resolve.yaml"
    path.write_text(yaml.safe_dump(doc))
    return path


@pytest.mark.parametrize("key", ["az_dt_sub_max", "az_guard_f"])
def test_keys_type_checked(key, sinker, tmp_path):
    """Each of the two keys is a real number or null: a string, ``True`` and
    ``np.bool_(True)`` are refused by ``DiffusionConfig`` (and ``"5"`` and
    ``true`` through ``load_config`` on a YAML file); ``5``, ``np.int64(5)``,
    ``np.float32(5)``, ``-1.0`` and ``inf`` are accepted (the range and the
    finiteness are checked when the column step is active, before the run)
    and stored as a Python ``float``. The run record of a run whose column
    step is active (the test module ``sinker`` in a 3-D run) writes the set
    key as a number: ``"az_dt_sub_max":5.0``, not the string ``"5.0"`` that
    the record's ``default=str`` gives a NumPy scalar.

    Mutants: the type check ``isinstance(x, (int, float))`` -> red (``True``
    accepted); the value stored as given -> red (``np.float32`` kept, the
    record reads ``"5.0"``)."""
    from kelp import resume
    from kelp.core.config import DiffusionConfig, load_config

    for bad in ("5", True, np.bool_(True)):
        with pytest.raises(ValueError, match=f"numerics.diffusion.{key}"):
            DiffusionConfig(**{key: bad})
    for bad in ("5", True):
        with pytest.raises(ValueError, match=f"numerics.diffusion.{key}"):
            load_config(str(_resolve_yaml(tmp_path, {key: bad})))
    for good in (5, np.int64(5), np.float32(5), -1.0, float("inf")):
        got = getattr(DiffusionConfig(**{key: good}), key)
        assert type(got) is float, (good, type(got))
        assert got == float(good)
    assert getattr(DiffusionConfig(), key) is None
    assert getattr(load_config(str(_resolve_yaml(tmp_path, {key: 5}))).numerics.diffusion, key) == 5.0

    cfg = load_config(str(_resolve_yaml(tmp_path, {}, modules={"sinker": {}})))
    cfg.numerics.diffusion = DiffusionConfig(**{key: np.float32(_RECORD_VALUE[key])})
    text = resume.run_record(cfg, None, selection={}, outputs={})
    assert _RECORD_TEXT[key] in text, text
    assert json.loads(text)["run"]["numerics"]["diffusion"][key] == _RECORD_VALUE[key]


#: the two keys of the runs with an active column step
ACTIVE_KEYS = {"az_dt_sub_max": 900.0, "az_guard_f": 0.5}


def _diffusion_keys(record: dict) -> dict:
    """The two keys in the ``run`` section of a record, those present."""
    diffusion = record["run"]["numerics"]["diffusion"]
    return {k: diffusion[k] for k in ACTIVE_KEYS if k in diffusion}


@pytest.mark.parametrize("three_d, keyed", [(True, False), (True, True), (False, True)],
                         ids=["3d_unset", "3d_set", "2d_set"])
def test_record_with_an_active_column_step(three_d, keyed, sinker, tmp_path, monkeypatch, capsys):
    """A run with the test module ``sinker`` and a ``counts`` item, cut by
    ``--stop-every 3`` and continued with ``--resume`` (6 steps), then
    launched once more after it is complete: in a 3-D run (the column step
    active) the run record and the statistics compatibility record carry the
    two keys when they are set, with their values, and neither when they are
    unset; in a 2-D run (no column step) neither record carries the set keys.
    The last launch exits 0 at the early complete-run check, before the mesh:
    the record that check builds without a mesh is the record the run built
    with it (``_resume_prepare``), so ``_resume_prepare`` is not called.

    Mutants: the active rule without the 3-D condition in one of the two
    places (the record built without a mesh, or with one) -> red (2-D: the
    early check misses and calls ``_resume_prepare``, or the records carry
    the keys); ``run_sections`` keeping the keys when they are unset -> red
    (3-D unset: ``null`` keys)."""
    import kelp.tracking as tracking
    from kelp.cli.main import main
    from kelp.core.config import load_config
    from tests._gen_golden_stores import _ZMODE, _ZNUM, _deep, _yaml3d, _zlevel_files

    mesh, data = _zlevel_files(tmp_path, depth=_deep, eta=[0.0] * 8, n_time=8)
    keys = ACTIVE_KEYS if keyed else {}
    diffusion = {**DIFFUSION, **keys} if three_d else dict(keys)
    mode = dict(_ZMODE) if three_d else {**_ZMODE, "Fdrift2D": True, "Fdrift3D": False}
    cfg = _yaml3d(tmp_path, mesh={"type": "fesom2", "meshpath": str(mesh)}, data=data,
                  seeds=SEEDS, mode=mode,
                  numerics={**_ZNUM, "integrator": "rk2", "diffusion": diffusion},
                  time_={"start_time_idx": 0, "n_steps": 6}, statistics=STATS,
                  modules={"sinker": {}}, output="out.nc")
    loaded = load_config(str(cfg))
    assert loaded.modules == {"sinker": {}}
    assert bool(loaded.mode.Fdrift3D) is three_d

    calls = []
    original = tracking._resume_prepare

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(tracking, "_resume_prepare", counted)
    argv = ["run", str(cfg), "--resume", "--stop-every", "3"]
    assert main(argv) == 75
    assert main(argv) == 0
    assert len(calls) == 2
    capsys.readouterr()
    assert main(argv) == 0
    out = capsys.readouterr().out
    assert "resume: the run is complete" in out and "nothing to do" in out, out
    assert len(calls) == 2, "the early complete-run check missed: _resume_prepare was called"

    record = _run_record(tmp_path / "out.nc")
    compat = json.loads(_compat(tmp_path / "out_stats.zarr")["run"]["text"])
    want = ACTIVE_KEYS if (three_d and keyed) else {}
    assert _diffusion_keys(record) == want
    assert _diffusion_keys({"run": compat}) == want
    for k, v in want.items():
        assert type(record["run"]["numerics"]["diffusion"][k]) is float, k
