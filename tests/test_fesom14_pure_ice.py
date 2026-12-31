"""Pure ice (``modules.sea_ice`` ``mode: pure``) with FESOM 1.4 files: speeds with one value per 2-D node are
the velocity of a 2-D run.  The mesh comes from the ocean files, the ice from files of its own; all data
is synthetic."""
from __future__ import annotations

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
pytest.importorskip("cftime")
import yaml  # noqa: E402

from tests import test_fesom14_tracking as ft  # noqa: E402
from tests._shelf_case import kelp  # noqa: E402
from tests.test_fesom14_streams import LEV, SEA, _east, _file  # noqa: E402

ONE = np.ones((12, 25))


def _case(tmp_path, monkeypatch, *, cover=0.9, mode=None, numerics=None, data=None):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))
    sea = ft._data(tmp_path / "sea", {v: ft._zero for v in ("uo", "vo", "wo")})
    _file(tmp_path / "ice" / "ice.nc", {"siu": (SEA, 0.1 * ONE), "siv": (SEA, 0 * ONE), "sic": (SEA, cover * ONE)},
          days=np.arange(1.0, 13.0), epoch="2000-01-01", calendar="proleptic_gregorian")
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump({
        "mode": {"Fdrift2D": True, "var_u": "siu", "var_v": "siv", **(mode or {})},
        "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True, "uv_interp": "barycentric",
                     **(numerics or {})},
        "mesh": {"type": "fesom14", "meshpath": str(sea)},
        "data": {"ncinput": str(tmp_path / "ice"), "output_path": str(tmp_path / "tracks.nc"),
                 "inicloud": str(ft._seeds(tmp_path / "seeds.dat", [(12.1, 41.6, 0.0)])), **(data or {})},
        "time": {"start_time_idx": 0, "n_steps": 24},
        "modules": {"sea_ice": {"mode": "pure", "conc_var": "sic"}}}))
    return cfg


def test_ice_with_the_clock_of_the_files(tmp_path, monkeypatch):
    """0.1 m/s for a day; no key says how the records are stamped, the files do.  Mutants: the clock asked
    for; the speeds asked for on the levels; the mesh looked for in the files of the ice speed."""
    cfg = _case(tmp_path, monkeypatch)
    info = kelp("info", cfg)
    assert info.code == 0, info.err
    assert "the clock of the files" in info.out, info.out
    done = kelp("run", cfg)
    assert done.code == 0, done.err
    with netCDF4.Dataset(str(tmp_path / "tracks.nc")) as nc:
        out = {n: np.ma.filled(nc[n][:], np.nan) for n in ("lon", "lat")}
    np.testing.assert_allclose(_east(out), 0.1, rtol=1e-3)


def test_the_temperature_under_the_ice(tmp_path, monkeypatch):
    """A field on the levels of the ocean, in files of its own beside the ice, is sampled at its first level.
    Mutant: every field on levels asked for in the layout of the speeds."""
    cfg = _case(tmp_path, monkeypatch, mode={"sample_vars": ["thetao"]})
    level = np.arange(4)[:, None]
    warm = np.broadcast_to(np.where(level < ft.NCOL, 1.0 + 2.0 * level, np.nan), (12, 4, 25))
    _file(tmp_path / "ice" / "thetao.nc", {"thetao": (LEV, warm)}, days=np.arange(1.0, 13.0), epoch="2000-01-01",
          calendar="proleptic_gregorian")
    info = kelp("info", cfg)
    assert info.code == 0, info.err
    done = kelp("run", cfg)
    assert done.code == 0, done.err
    with netCDF4.Dataset(str(tmp_path / "tracks.nc")) as nc:
        np.testing.assert_allclose(np.ma.filled(nc["thetao"][0], np.nan), 1.0, rtol=1e-6)


def test_open_water_ends_a_particle(tmp_path, monkeypatch):
    """The speed the model keeps without ice moves nothing: the particle lies in the open western half."""
    done = kelp("run", _case(tmp_path, monkeypatch, cover=np.where(ft.LON > 13.5, 0.9, 0.0)))
    assert done.code == 0, done.err
    with netCDF4.Dataset(str(tmp_path / "tracks.nc")) as nc:
        assert (np.asarray(nc["status"][0, 1:]) != 1).all()


@pytest.mark.parametrize("mode,said", [
    ({"Fdrift2D": False, "Fdrift3D": True, "var_w": "siu"}, "not a FESOM 1.4 3-D data layout"),
    ({"sigma_mean": True}, "mode.sigma_mean")], ids=["3-D", "depth mean"])
def test_a_surface_speed_is_no_column(tmp_path, monkeypatch, mode, said):
    from kelp.core.config import ModeConfig
    from kelp.readers.fesom14 import Fesom14Reader
    from kelp.core.config import MeshConfig
    _case(tmp_path, monkeypatch)
    cfg = ModeConfig(var_u="siu", var_v="siv", **mode)
    with pytest.raises(ValueError, match=said):
        ds = Fesom14Reader.open_dataset(str(tmp_path / "ice"), mode_cfg=cfg)
        mesh = Fesom14Reader.load_mesh(MeshConfig(type="fesom14", meshpath=str(tmp_path / "sea")), cfg)
        Fesom14Reader.probe_uv_layout(ds, cfg, mesh)


def test_a_surface_speed_beside_a_column(tmp_path):
    """u with one value per node and v on the levels are no pair."""
    from kelp.core.config import ModeConfig
    from kelp.readers.fesom14 import Fesom14Reader
    from tests.test_fesom14_streams import LEV
    _file(tmp_path / "a.nc", {"siu": (SEA, np.ones((3, 5))), "vo": (LEV, np.ones((3, 4, 5)))})
    with pytest.raises(ValueError, match="layout of the velocities"):
        Fesom14Reader.open_dataset(str(tmp_path / "a.nc"), mode_cfg=ModeConfig(var_u="siu", var_v="vo"))
