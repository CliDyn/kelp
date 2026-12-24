"""``numerics.diffusion.az_dt_sub_max``, the longest sub-step of the ``A_z`` kick, in the
configuration and in the records of a run with an active vertical column step; without one:
``tests/test_az_substeps.py``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

#: the diffusion block of the run: the constant vertical ``A_z`` kick, no horizontal diffusion
DIFFUSION = {"enabled": True, "az_enabled": True, "az_const": 1.0e-3}
#: a statistics section of one ``counts`` item (its store carries the compatibility record)
STATS = {"grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}}},
         "items": [{"name": "presence", "type": "counts", "grid": "g", "by": ["cell"]}]}
SEEDS = [(4.6, 4.8, 20.0), (5.2, 5.1, 30.0), (4.9, 5.3, 45.0), (5.4, 4.7, 10.0),
         (4.4, 5.5, 60.0), (5.6, 5.4, 35.0)]


def _run_record(path: Path) -> dict:
    import netCDF4
    with netCDF4.Dataset(str(path)) as ds:
        return json.loads(ds.getncattr("kelp_run_record"))


def _compat(store: Path) -> dict:
    import zarr
    return dict(zarr.open_group(str(store), mode="r").attrs)["compat"]


# ---------------------------------------------------------------------------
# the key's type, and the records of a run whose column step is active
# ---------------------------------------------------------------------------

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


def test_key_type_checked(sinker, tmp_path):
    """The key is a real number or null: a string, ``True`` and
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

    key = "az_dt_sub_max"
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
    cfg.numerics.diffusion = DiffusionConfig(**DIFFUSION, **{key: np.float32(5.0)})
    text = resume.run_record(cfg, None, selection={}, outputs={})
    assert '"az_dt_sub_max":5.0' in text, text
    assert json.loads(text)["run"]["numerics"]["diffusion"][key] == 5.0


#: the key of the runs with an active column step
ACTIVE_KEYS = {"az_dt_sub_max": 900.0}


def _diffusion_keys(record: dict) -> dict:
    """The key in the ``run`` section of a record, where present."""
    diffusion = record["run"]["numerics"]["diffusion"]
    return {k: diffusion[k] for k in ACTIVE_KEYS if k in diffusion}


@pytest.mark.parametrize("three_d, keyed", [(True, False), (True, True), (False, True)],
                         ids=["3d_unset", "3d_set", "2d_set"])
def test_record_with_an_active_column_step(three_d, keyed, sinker, tmp_path, monkeypatch, capsys):
    """A run with the test module ``sinker`` and a ``counts`` item, cut by
    ``--stop-every 3`` and continued with ``--resume`` (6 steps), then
    launched once more after it is complete: in a 3-D run (the column step
    active) the run record and the statistics compatibility record carry the
    key when it is set, with its value, and not when it is unset (a constant
    ``A_z``); in a 2-D run (no column step) neither record carries the set key.
    The last launch exits 0 at the early complete-run check, before the mesh:
    the record that check builds without a mesh is the record the run built
    with it (``_resume_prepare``), so ``_resume_prepare`` is not called.

    Mutants: the active rule without the 3-D condition in one of the two
    places (the record built without a mesh, or with one) -> red (2-D: the
    early check misses and calls ``_resume_prepare``, or the records carry
    the key); ``run_sections`` keeping the key when it is unset -> red
    (3-D unset: a ``null`` key)."""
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
