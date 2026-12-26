"""The two checks of a new dataset that the skill ``kelp-run`` ships (``scripts/w_sign.py``,
``scripts/record0.py``): they open the data as a run does.
"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import xarray as xr

from tests import _shelf_case as shelf
from tests import test_lonlat_centre_records as centre
from tests._fesom2_synth import grid_geometry
from tests._mitgcm_files import save
from tests.test_mitgcm_moving import MASS, RSTAR, _basin, _files, _only
from tests.test_mitgcm_reader import _yaml

SCRIPTS = Path(__file__).resolve().parents[1] / ".claude/skills/kelp-run/scripts"


def _script(name, cfg, monkeypatch, capsys):
    """The lines a script prints; its exit code must be 0."""
    monkeypatch.setattr(sys, "argv", [name, str(cfg)])
    capsys.readouterr()
    try:
        runpy.run_path(str(SCRIPTS / name))
    except SystemExit as stop:
        assert not stop.code
    return capsys.readouterr().out.splitlines()


def _scaled(case, name, factors):
    path = case.data / f"{name}.fesom.2010.nc"
    with xr.open_dataset(path) as ds:
        ds = ds.load()
    ds[name][:] = xr.DataArray(factors, dims="time")
    ds.to_netcdf(path, encoding={"time": {"units": "seconds since 2010-01-01"}})


@pytest.fixture
def pacific(tmp_path, monkeypatch):
    """The synthetic shelf moved to the equator: w upward 1e-5 m/s, ssh 0 in record 0."""
    monkeypatch.setattr(shelf, "grid_geometry", lambda *a: grid_geometry(21, 5, -140.0, -0.2, 0.1))
    case = shelf.build(tmp_path / "in", n_records=4)
    _scaled(case, "w", [1e-5] * 4)
    _scaled(case, "ssh", [0.0, 0.1, 0.1, 0.1])
    return case, shelf.config(case, tmp_path, [[-139.0, 0.0, 5.0]])


def test_a_store_with_w_and_ssh(pacific, monkeypatch, capsys):
    case, cfg = pacific
    line, = [ln for ln in _script("w_sign.py", cfg, monkeypatch, capsys) if ln.startswith("mean w")]
    assert line == "mean w (file) = +1.00e-05 m/s at 40 m over 105 nodes -> mode.w_positive: up"
    out = _script("record0.py", cfg, monkeypatch, capsys)
    assert out[-3:] == [f"record {t}: ssh zero fraction {zero}" for t, zero in ((0, "1.000"), (2, "0.000"), (3, "0.000"))]
    _scaled(case, "ssh", [0.0] * 4)                       # nothing to see in it
    _scaled(case, "unod", [0.0, 0.1, 0.1, 0.1])
    out = _script("record0.py", cfg, monkeypatch, capsys)
    assert "eta is 0 in every record" in out[-5]
    assert out[-4:-1] == [f"record {t}: rms of the velocity components {u} m/s"
                          for t, u in ((0, "0.0000"), (2, "0.1000"), (3, "0.1000"))]


def test_a_grid_whose_w_is_computed(tmp_path, monkeypatch, capsys):
    """The transport form opens only with the mesh of the run and its ``mesh.moving_layers``."""
    grid, data, _ = _files(_basin())
    save(tmp_path, grid, _only(data, MASS))
    cfg = _yaml(tmp_path, [5.45, 0.0, 1.0], three_d=True, **RSTAR)
    line, = _script("w_sign.py", cfg, monkeypatch, capsys)
    assert line.startswith("no sign to check: mesh.type mitgcm computes w")
    out = _script("record0.py", cfg, monkeypatch, capsys)
    assert "eta is 0 in every record" in out[-5] and all("rms of the velocity" in ln for ln in out[-4:-1])


def test_a_grid_with_w_of_the_files_in_its_cells(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(centre, "WIDE", (centre.WIDE[0] - 140.0, centre.WIDE[1]))
    centre._box(tmp_path, u=0.1, w=-1e-5)                # downward: the file has another sign than it says
    cfg = centre._run(tmp_path, seeds=[-129.5, 0.0, 25.0])
    line = _script("w_sign.py", cfg, monkeypatch, capsys)[-1]
    assert line.startswith("mean w (file) = -1.00e-05 m/s at 40 m over ") and line.endswith("mode.w_positive: down")
    assert "eta is 0 in every record" in _script("record0.py", cfg, monkeypatch, capsys)[-5]
