"""``data.ts_convention`` in the run record and the statistics compatibility record.

The convention changes the result of a module only when the module reads it
(``Module.reads_ts_convention()``).  Both records then carry ``teos10``; every other run keeps
the records it had.  The buoyancy module with its method replaced stands in for such a module.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest
import yaml

from kelp.engine import registry

LEVELS = (0.0, 10.0, 20.0)
BUOYANCY = {"buoyancy": {"w_sink": {"source": "constant", "value": 1e-3},
                         "surface_outcome": "clamp_alive", "bed_outcome": "clamp_alive"}}
COUNTS = {"grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
          "items": [{"name": "n", "type": "counts", "by": ["cell"], "grid": "g"}]}
_FACTS = dict(backend="numba", mesh="fesom2", vertical="2d", integrator="rk2", diffusion="off",
              composition=None, time_dir=1.0)


def convention_config(workdir, value, *, modules, statistics=None):
    """The loaded configuration of the column case with ``data.ts_convention`` ``value`` (None:
    the key left out)."""
    from kelp.core.config import load_config
    from tests import _column_mesh as cm
    mesh, data = cm.column_files(workdir, LEVELS)
    path = cm.column_config(workdir, mesh, data, cm.seed_rows([5.0]), dt=60.0, n_steps=2,
                            modules=modules, statistics=statistics)
    if value is not None:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        doc["data"]["ts_convention"] = value
        path.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")
    return load_config(str(path))


def _records(config):
    """``(run record, compatibility record)`` with every text parsed."""
    from kelp.resume import run_record
    from kelp.statistics.collection import compat_record, resolve_inputs
    run = json.loads(run_record(config, None, selection={}, outputs={}))
    compat = compat_record(config, None, temporal_interp=True, composition=None,
                           time_averaging="instant", inputs=resolve_inputs(config.statistics))
    return run, {name: json.loads(section["text"]) for name, section in compat.items()}


def _three(base):
    """The records of the configuration ``base`` (no key) and of its ``eos80`` and ``teos10``
    forms."""
    return [_records(base)] + [
        _records(replace(base, data=replace(base.data, ts_convention=value)))
        for value in ("eos80", "teos10")]


@pytest.mark.parametrize("modules", [None, BUOYANCY], ids=["no_module", "buoyancy"])
def test_records_unchanged_without_a_reading_module(tmp_path, modules):
    """No module of the run reads the convention: both records are the same for no key,
    ``eos80`` and ``teos10``, and name no convention.

    Mutant: the key added to every ``teos10`` run with a module -> red."""
    unset, eos80, teos10 = _three(convention_config(tmp_path, None, modules=modules,
                                                    statistics=COUNTS))
    assert unset == eos80 == teos10
    for record in unset:
        assert "ts_convention" not in record["run"]["data"]


def test_records_carry_teos10_with_a_reading_module(tmp_path, monkeypatch):
    """A module that reads the convention: both records carry ``run.data.ts_convention:
    teos10``, an ``eos80`` run names nothing and keeps the records it had.

    Mutant: ``run_sections`` not putting the key back -> red."""
    from kelp.modules.buoyancy import Buoyancy
    config = convention_config(tmp_path, None, modules=BUOYANCY, statistics=COUNTS)
    plain = _records(config)
    monkeypatch.setattr(Buoyancy, "reads_ts_convention", lambda self: True, raising=False)
    unset, eos80, teos10 = _three(config)
    assert unset == eos80 == plain
    for record, before in zip(teos10, plain):
        assert record["run"]["data"].pop("ts_convention") == "teos10"
        assert record == before


def _resolved(cls):
    registry.register_module(cls)
    return registry.resolve_modules({cls.name: {}}, registry.RunFacts(**_FACTS))


@pytest.mark.parametrize("value, type_name", [(1, "int"), (np.bool_(True), "numpy.bool"),
                                              (None, "NoneType")])
def test_reads_ts_convention_must_be_bool(monkeypatch, value, type_name):
    """Anything but a Python bool is refused when the modules are resolved.

    Mutant: the check left out -> no error, red."""
    from tests._module_probe import make_module
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    cls = make_module("reader", 50)
    cls.reads_ts_convention = lambda self: value
    with pytest.raises(TypeError) as err:
        _resolved(cls)
    assert str(err.value) == ("modules.reader: reads_ts_convention must return a bool, got "
                              f"{type_name}")


def test_reads_ts_convention_default_and_lookup(tmp_path, monkeypatch):
    """The default is False; ``reads_ts_convention_config`` resolves nothing without modules; an
    optional table without the key resolves and reads False.

    Mutant: ``optional["reads_ts_convention"]`` looked up without its guard -> ``KeyError``, red."""
    from tests._module_probe import make_module
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    assert _resolved(make_module("plain", 50)).modules[0].optional["reads_ts_convention"] is False
    without = convention_config(tmp_path / "a", "teos10", modules=None)
    config = convention_config(tmp_path / "b", "teos10", modules=BUOYANCY)
    assert registry.reads_ts_convention_config(config) is False
    from kelp.modules.buoyancy import Buoyancy
    with monkeypatch.context() as m:
        m.setattr(Buoyancy, "reads_ts_convention", lambda self: True, raising=False)
        assert registry.reads_ts_convention_config(config) is True
        m.setattr(registry, "OPTIONAL_METHODS", {"later_method": lambda mod: "default"})
        assert registry.reads_ts_convention_config(config) is False
    monkeypatch.setattr(registry, "resolve_config", None)     # a call would raise
    assert registry.reads_ts_convention_config(without) is False
