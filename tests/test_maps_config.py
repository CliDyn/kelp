"""The ``data.maps`` section: its strict parser, the paths, the run and
compatibility records, and the refusal of a map no module reads.

A map is one static 2-D variable of a file of the user.  Without the key every
record keeps its bytes; with it the run record carries the canonical settings
and the fingerprint of the file.
"""
from __future__ import annotations

import io
import json
import os
from contextlib import redirect_stderr

import pytest
import yaml

from kelp.core.config import (AppConfig, DataConfig, MapConfig, NumericsConfig, _resolve_paths,
                              load_config, parse_maps)
from tests._info_refusal import refusal

KEYS = "path, variable, positive, units, lon_name, lat_name"
UNREAD = "data.maps.bed is read by no module; remove it"


def _map(path="bed.nc", **kw):
    return {"path": str(path), "variable": "z", "positive": "up", **kw}


def _config(tmp_path, maps=None):
    data = DataConfig(ncinput=str(tmp_path / "ocean.nc"), time_averaging="instant", maps=maps)
    return AppConfig(numerics=NumericsConfig(dt=3600.0), data=data)


def _record(config):
    from kelp.resume import run_record
    return json.loads(run_record(config, None, selection={"n_particles": 1}, outputs={}))


def test_parsed(tmp_path):
    """Every key is kept; an absent one is None; ``None`` and an empty section are no map."""
    maps = parse_maps({"bed": _map(units="m", lon_name="x", lat_name="y"),
                       "b_2": {"path": "b.zarr", "variable": "deptho"}}, None)
    assert maps == {
        "bed": MapConfig("bed", "bed.nc", "z", "up", "m", "x", "y"),
        "b_2": MapConfig("b_2", "b.zarr", "deptho")}
    assert maps["b_2"].canonical() == {
        "name": "b_2", "path": "b.zarr", "variable": "deptho", "positive": None, "units": None,
        "lon_name": None, "lat_name": None}
    assert parse_maps(None, None) is None and parse_maps({}, None) is None


@pytest.mark.parametrize("raw, said", [
    ([1], f"data.maps: [1]; valid: a mapping of map names to their settings ({KEYS})"),
    ({"Bed": _map()}, "data.maps.Bed: the name 'Bed' is refused; valid: a lower-case letter "
     "followed by at most 31 lower-case letters, digits or underscores"),
    ({"bed": "bed.nc"}, "data.maps.bed: the settings are 'bed.nc'; valid: a mapping of the keys "
     + KEYS),
    ({"bed": _map(sign=1, colour=2)}, "data.maps.bed: unknown keys 'sign', 'colour'; valid: "
     + KEYS),
    ({"bed": {"variable": "z"}}, "data.maps.bed: path is required; valid: one file or Zarr "
     "store"),
    ({"bed": {"path": "bed.nc"}}, "data.maps.bed: variable is required; valid: the name of a "
     "variable of the file"),
    ({"bed": dict(_map(), path=["a.nc", "b.nc"])}, "data.maps.bed: path ['a.nc', 'b.nc']; "
     "valid: one file or Zarr store, not a list"),
    ({"bed": _map("bed_*.nc")}, "data.maps.bed: path 'bed_*.nc' is a pattern; valid: one file "
     "or Zarr store"),
    ({"bed": _map(positive="upward")}, "data.maps.bed: positive 'upward'; valid: up (the values "
     "are heights) or down (they are depths)"),
    ({"bed": _map(units=1)}, "data.maps.bed: units 1; valid: a units text"),
    ({"bed": _map("bed.grib")}, None),
])
def test_refused(raw, said):
    with pytest.raises(ValueError) as exc:
        parse_maps(raw, None)
    if said is None:
        assert "data.maps.bed: path 'bed.grib' is a GRIB file" in str(exc.value)
    else:
        assert str(exc.value) == said


def _yaml(tmp_path, maps, modules=None):
    doc = {"mode": {"Fdrift2D": True, "time_dir": 1.0},
           "numerics": {"dt": 3600.0, "integrator": "euler"},
           "mesh": {"type": "fesom2", "meshpath": "mesh"},
           "data": {"ncinput": "ocean", "inicloud": "seeds.txt",
                    "output_path": str(tmp_path / "out" / "traj.nc"),
                    "time_averaging": "instant", "maps": maps},
           "time": {"start_time_idx": 0, "n_steps": 2}}
    if modules is not None:
        doc["modules"] = modules
    path = tmp_path / "conf" / "cfg.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "out").mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(doc, sort_keys=False))
    return path


def test_paths(tmp_path, monkeypatch):
    """A relative path is taken from the folder of the configuration, not from the working
    directory; of a configuration built in code when its paths are resolved.

    Mutant: ``parse_maps(..., None)`` in ``load_config`` -> red (the path stays relative).
    """
    import kelp.core.config as config_mod
    monkeypatch.setattr(config_mod, "refuse_unread_streams", lambda cfg: None)
    monkeypatch.chdir(tmp_path)
    cfg = load_config(str(_yaml(tmp_path, {"bed": _map("maps/bed.nc")})))
    conf = (tmp_path / "conf").resolve()
    assert cfg.data.maps["bed"].path == str(conf / "maps" / "bed.nc")
    cfg = _config(tmp_path, {"bed": _map()})
    assert cfg.data.maps == {"bed": MapConfig("bed", "bed.nc", "z", "up")}
    _resolve_paths(cfg, conf)
    assert cfg.data.maps["bed"].path == str(conf / "bed.nc")


@pytest.mark.parametrize("modules", [None, {}], ids=["absent", "empty"])
def test_unread_without_modules(tmp_path, modules):
    """A map in a run without modules is refused by every entry, and nothing is written."""
    from kelp.cli.main import main as cli_main
    from kelp.tracking import run_tracking
    path = _yaml(tmp_path, {"bed": _map()}, modules)
    with pytest.raises(ValueError) as exc:
        load_config(str(path))
    assert str(exc.value) == UNREAD
    err = io.StringIO()
    with redirect_stderr(err):
        assert cli_main(["info", str(path)]) == 1
    assert err.getvalue() == f"error: {UNREAD}\n"
    with refusal(ValueError) as exc:
        cli_main(["run", str(path)])
    assert str(exc.value) == UNREAD
    with pytest.raises(ValueError) as exc:
        run_tracking(_config(tmp_path, {"bed": _map()}))
    assert str(exc.value) == UNREAD
    assert not list((tmp_path / "out").iterdir())


def test_records(tmp_path):
    """The run record holds the settings and the fingerprint of the file, so another file
    under the same name is another run; without maps it has neither key.

    Mutants: ``maps.<name>`` left out of ``data_stat`` -> red (the changed file has the same
    record); ``maps`` left out of ``RUN_RECORD_DROP_IF_NONE`` -> red (``maps: null``).
    """
    from kelp.statistics.collection import _COMPAT_DROP_IF_NONE
    bed = tmp_path / "bed.nc"
    bed.write_bytes(b"CDF\x01" + bytes(60))
    none = _record(_config(tmp_path))
    with_map = _record(_config(tmp_path, {"bed": _map(bed)}))
    assert "maps" not in none["run"]["data"] and "maps" in _COMPAT_DROP_IF_NONE["data"]
    assert with_map["run"]["data"].pop("maps") == {
        "bed": {"name": "bed", "path": str(bed), "variable": "z", "positive": "up",
                "units": None, "lon_name": None, "lat_name": None}}
    stamp = with_map["data_stat"].pop("maps.bed")
    assert with_map == none
    bed.write_bytes(b"CDF\x01" + bytes(61))
    os.utime(bed, ns=(1, 1))
    assert _record(_config(tmp_path, {"bed": _map(bed)}))["data_stat"]["maps.bed"] != stamp
