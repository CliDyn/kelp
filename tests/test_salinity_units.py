"""A salinity in kg/kg (0.035 instead of 35), told by its ``units``: refused before any output by all
that compute with it, in ``kelp info`` and ``kelp run``; stored as it is where it is only sampled."""
from __future__ import annotations

import netCDF4 as nc
import pytest

from kelp.api.seawater import check_salinity
from tests import _column_mesh as cm
from tests import _fouling_runs as fr
from tests import _iceberg_case as berg
from tests import _oil_case as oil
from tests import _shelf_case as shelf
from tests._shelf_case import kelp
from tests.test_buoyancy_v3_runs import _buoyancy, _sphere
from tests.test_oil_config import section as oil_section

SAID = ("the salinity variable salt has units 'kg kg-1', so its values are near 0.035; valid: practical "
        "salinity or g/kg (near 35): multiply the variable by 1000 and set its units to g/kg")


@pytest.fixture(autouse=True)
def _folder(tmp_path_factory, monkeypatch):
    """A folder of the test's own for the generated drivers."""
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path_factory.mktemp("generated")))


def _relabel(path, units="kg kg-1"):
    with nc.Dataset(path, "a") as ds:
        ds["salt"].units = units


def _refused(cfg, said, output="out.nc", shown=""):
    """``shown``: what ``kelp info`` puts in front of the text."""
    for command, front in (("info", shown), ("run", "")):
        done = kelp(command, cfg)
        assert (done.code, done.err.splitlines()[-1:]) == (1, [f"error: {front}{said}"]), (command, done)
    assert not (cfg.parent / output).exists()


def test_settling_law(tmp_path):
    files = cm.column_files(tmp_path, (0.0, 10.0, 20.0), n_time=3,
                            scalars={"temp": ([10.0] * 3, "degC"), "salt": ([0.035] * 3, "kg kg-1")})
    cfg = cm.column_config(tmp_path / "run", *files, cm.seed_rows([5.0]), dt=600.0, n_steps=2,
                           modules=_buoyancy("stokes", _sphere(5e-5, 2650.0)))
    _refused(cfg, f"modules.buoyancy: {SAID}")


def test_biofouling(tmp_path):
    cfg = fr.bf_run(tmp_path, scalars={"salt": (0.035, "kg kg-1")}, n_steps=2)
    _refused(cfg, f"modules.biofouling: {SAID}")


def test_oil(tmp_path):
    files = oil.box(tmp_path, hours=2)
    _relabel(files.data)
    cfg = oil.spill_config(tmp_path / "run", files, [(4.75, 4.75, 0.0, 0.0, 1000.0)],
                           oil_section(mass_max_kg=1000.0), n_steps=2, aux=oil.streams(files, "atmos", "waves"))
    _refused(cfg, f"modules.oil: {SAID}")


@pytest.mark.parametrize("settings", [{}, {"basal_law": "three_equation"},
                                      {"basal_gate": "none", "side_melt": "rackow2017"}],
                         ids=["freezing_gate", "three_equations", "side_melt"])
def test_iceberg(tmp_path, settings):
    sea = berg.ocean(tmp_path, days=[0, 1])
    _relabel(sea.data)
    cfg = berg.berg_config(tmp_path / "run", sea, [berg.row(berg.LON0, berg.LAT0, 300.0, 200.0, 100.0)],
                           {"atmos": berg.wind(tmp_path, [0, 0.25, 0.5, 0.75, 1])}, dt=3600.0,
                           n_steps=2, berg=settings)
    _refused(cfg, f"modules.iceberg: {SAID}")


def _statistics(tmp_path, **more):
    files = shelf.build(tmp_path, extra={"temp": 10.0, "salt": 0.035})
    with nc.Dataset(files.data / "temp.fesom.2010.nc", "a") as ds:
        ds["temp"].units = "degC"
    _relabel(files.data / "salt.fesom.2010.nc")
    return shelf.config(files, tmp_path / "run", [[0.5, 60.2, 5.0]], n_steps=2, top={"statistics": {
        "grids": {"g": {"lonlat": {"lon": [0.0, 2.0, 1.0], "lat": [60.0, 61.0, 1.0]}}},
        "variables": ["temp", "salt"], **more,
        "quantities": {q: {"quantum": 1e-6, "max": 100.0} for q in more["items"][0]["quantities"]}}})


def test_derived_density(tmp_path):
    cfg = _statistics(
        tmp_path, derived={"sigma2": {"formula": "sigma2_teos10", "theta": "temp", "salinity": "salt"}},
        items=[{"name": "s", "type": "sums", "grid": "g", "by": ["cell"], "quantities": ["sigma2"]}])
    _refused(cfg, f"statistics.derived.sigma2.salinity: {SAID}", "tracks.nc", "statistics: ")


def test_a_mean_of_the_salinity_is_no_density(tmp_path):
    cfg = _statistics(tmp_path, items=[{"name": "s", "type": "sums", "grid": "g", "by": ["cell"],
                                        "quantities": ["salt"]}])
    assert kelp("info", cfg).code == 0


def test_sampled_salinity_is_stored(tmp_path):
    files = shelf.build(tmp_path, extra={"salt": 0.035})
    _relabel(files.data / "salt.fesom.2010.nc")
    cfg = shelf.config(files, tmp_path / "run", [[0.5, 60.2, 5.0]], n_steps=2,
                       mode={"sample_vars": ["salt"]})
    assert kelp("run", cfg).code == 0


@pytest.mark.parametrize("units", ["kg/kg", "kg kg-1", "kg kg**-1", "kg kg^-1", "kg.kg-1", "kg*kg-1",
                                   "kg * kg-1", "kg*kg^-1", "kg*kg**-1", "kg / kg", "KG/KG", "KG KG-1"])
def test_spellings_refused(units):
    with pytest.raises(ValueError, match="near 0.035"):
        check_salinity(units, "salt")


@pytest.mark.parametrize("units", [None, "", "1", "1e-3", "0.001", "psu", "PSU", "g/kg", "g kg-1", "g*kg-1", "g / kg"])
def test_spellings_that_pass(units):
    check_salinity(units, "salt")
