"""Icebergs and lift-off from the bed with FESOM 1.4 files: currents, temperature and salinity on the levels.

The levels lie at 0, 10, 25 and 50 m (two in the north) and the current differs from level to level, not in space.
A berg moves with the integral of the line through the levels over its draft; a grain on the bed feels
the value of the last wet level."""
from __future__ import annotations

import numpy as np
import pytest

netCDF4 = pytest.importorskip("netCDF4")
pytest.importorskip("cftime")
import yaml  # noqa: E402

from tests import _iceberg_case as ic  # noqa: E402
from tests import _surface_drift_synth as sd  # noqa: E402
from tests import test_fesom14_tracking as ft  # noqa: E402
from tests._shelf_case import kelp  # noqa: E402

SPEED = np.array([0.4, 0.2, 0.1, -0.1])
M = 111120.0


def _run(tmp_path, monkeypatch, u, seeds, modules, *, streams=None, extra=None):
    monkeypatch.setenv("KELP_GENERATED_DIR", str(tmp_path / "generated"))
    sea = ft._data(tmp_path / "sea", {"uo": u, "vo": ft._zero, "wo": ft._zero, **(extra or {})})
    (tmp_path / "seeds.dat").write_text("".join(" ".join(map(str, s)) + "\n" for s in seeds))
    cfg = tmp_path / "run.yaml"
    cfg.write_text(yaml.safe_dump({
        "mode": {"Fdrift3D": True, "Fdrift2D": False},
        "numerics": {"dt": 3600.0, "integrator": "rk2", "temporal_interp": True, "uv_interp": "barycentric",
                     "w_interp": "barycentric", "sample_interp": "barycentric"},
        "mesh": {"type": "fesom14", "meshpath": str(sea)},
        "data": {"ncinput": str(sea), "inicloud": str(tmp_path / "seeds.dat"),
                 "output_path": str(tmp_path / "tracks.nc"), **({"aux_streams": streams} if streams else {})},
        "time": {"start_time_idx": 0, "n_steps": 24}, "modules": modules}))
    info = kelp("info", cfg)
    assert info.code == 0, info.err
    done = kelp("run", cfg)
    assert done.code == 0, done.err
    with netCDF4.Dataset(str(tmp_path / "tracks.nc")) as nc:
        return {n: np.ma.filled(v[:], np.nan) if v.dtype.kind == "f" else np.asarray(v[:])
                for n, v in nc.variables.items()}


def _calm(tmp_path):
    t0 = float((np.datetime64("2000-01-01") - np.datetime64("2005-01-01")) / np.timedelta64(1, "s"))
    sd.wind_file(tmp_path / "calm.nc", t0 + 21600.0 * np.arange(12), 0.0, 0.0,
                 lon=np.arange(8.0, 17.0), lat=np.arange(38.0, 47.0))
    return {"atmos": sd.stream(tmp_path / "calm.nc", sd.WIND_ROLES)}


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_a_berg_moves_with_the_mean_of_the_line(tmp_path, monkeypatch):
    """Mutants: the layer table for the levels; the top level in place of the mean."""
    speed = lambda t, z, lon, lat: np.interp(z, ft.LEVELS, SPEED) + 0 * (t + lon)
    drafts = np.array([4.0, 18.0, 45.0])
    seeds = [ic.row(11.3, 41.5, 600.0, 500.0, d / ic.RATIO) for d in drafts]
    out = _run(tmp_path, monkeypatch, speed, seeds, {"iceberg": {
        **ic.SIZE_COLUMNS, "atmos_stream": "atmos", "decay": False, "lock": False, "boundaries_as_coast": True}},
        streams=_calm(tmp_path))
    z = (np.arange(100_000) + 0.5) / 100_000
    mean = [np.interp(z * d, ft.LEVELS, SPEED).mean() for d in drafts]
    n = out["lon"].shape[1] - 1
    moved = (out["lon"][:, -1] - out["lon"][:, 0]) * M * np.cos(np.radians(41.5))
    np.testing.assert_allclose(moved, np.array(mean) * n * 3600.0, rtol=2e-3)


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_a_berg_melts_in_the_water_of_the_levels(tmp_path, monkeypatch):
    """Warm water down to the first 25 m, cold below: the mean over the draft makes the difference.
    Mutant: scalars on the levels refused as no field on the layers."""
    warm = lambda t, z, lon, lat: np.where(z < 20.0, 8.0, -1.8) + 0 * (t + lon)
    salt = lambda t, z, lon, lat: 34.0 + 0 * (t + z + lon)
    seeds = [ic.row(11.3, 41.5, 600.0, 500.0, d / ic.RATIO) for d in (10.0, 45.0)]
    out = _run(tmp_path, monkeypatch, ft._zero, seeds, {"iceberg": {
        **ic.SIZE_COLUMNS, "temp_var": "thetao", "salt_var": "so", "atmos_stream": "atmos", "lock": False,
        "boundaries_as_coast": True, "mass_quantum_kg": 1.0, "capsize": False, "side_melt": "merino2016"}},
        streams=_calm(tmp_path), extra={"thetao": warm, "so": salt})
    per_area = out["berg_melt_side"][:, -1] / np.array([10.0, 45.0])
    assert per_area[0] > 1.5 * per_area[1] > 0


@pytest.mark.filterwarnings("ignore::RuntimeWarning", "ignore::UserWarning")
def test_a_grain_on_the_bed_feels_the_last_wet_level(tmp_path, monkeypatch):
    """Drag 0.0025: 0.4 m/s give about 0.41 N/m2, 0.02 m/s 0.001 N/m2; the critical stress lies between.
    Mutant: the surface level."""
    west = lambda t, z, lon, lat: np.where(z >= 50.0, np.where(lon < 11.6, 0.4, 0.02),
                                           np.where(lon < 11.6, 0.02, 0.4)) + 0 * t
    out = _run(tmp_path, monkeypatch, west, [(10.4, 41.5, 49.0), (13.4, 41.5, 49.0)], {"buoyancy": {
        "w_sink": {"source": "constant", "value": 0.005}, "surface_outcome": "clamp_alive",
        "bed_outcome": "to_settled", "resuspend": {"critical_stress": 0.05, "rate": 1.0e-2, "height": 1.0}}})
    assert out["buoyancy_n_lifts"][0] > 0 and out["buoyancy_n_lifts"][1] == 0
