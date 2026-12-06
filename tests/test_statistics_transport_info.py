"""The bins and bytes of a ``face_transports`` item in ``kelp info`` and in the
run's summary.

The bins of the item are the elements of its listed face arrays together
(``outside`` and the weight twins are bytes, never bins); ``kelp info`` reads
the sizes of a lon-lat grid from its definition or from the lengths of a grid
file's coordinates, so the item's line needs no decoded input.
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from kelp.core.config import AppConfig, DataConfig, MeshConfig, NumericsConfig, TimeConfig
from kelp.core.particles import make_state
from kelp.statistics.collection import build_statistics_set
from kelp.statistics.config import format_bytes, info_lines, parse_statistics
from tests import _stats_synth as synth

N_STEPS = 3


def _grid_file(path, lon, lat):
    """A grid file with 1-D ``lon`` / ``lat`` cell centres."""
    xr.Dataset(coords={"lon": ("lon", np.asarray(lon, dtype=np.float64)),
                       "lat": ("lat", np.asarray(lat, dtype=np.float64))}).to_netcdf(path)
    return str(path)


def _section(tmp_path):
    reg = _grid_file(tmp_path / "reg.nc", 0.5 + np.arange(4), 0.5 + np.arange(4))
    glob = _grid_file(tmp_path / "glob.nc", 1.0 + 2.0 * np.arange(180), -89.0 + 2.0 * np.arange(90))
    return {
        "grids": {"g1": {"lonlat": {"lon": [0, 360, 1], "lat": [-90, 90, 1]}},
                  "r": {"lonlat": {"file": reg}},
                  "gf": {"lonlat": {"file": glob}}},
        "depth_bins": {"z": [0.0, 50.0, 100.0, 200.0, 500.0]},
        "variables": ["thetao"],
        "items": [
            {"name": "flux", "type": "face_transports", "grid": "g1",
             "faces": ["east", "north", "down"], "vertical": {"depth_bins": "z"}},
            {"name": "sec", "type": "face_transports", "grid": "r", "faces": ["north"],
             "vertical": {"variable": "thetao", "edges": [9.0, 10.0, 11.0]}},
            {"name": "gfz", "type": "face_transports", "grid": "gf", "faces": ["east", "north"],
             "vertical": {"depth_bins": "z"}},
            {"name": "plain", "type": "face_transports", "grid": "gf", "faces": ["east"]},
        ],
    }


def _config_and_case(tmp_path):
    case = synth.case_3d(n_time=4, scalars=True)
    numerics = NumericsConfig(dt=float(case.file_dt), integrator="euler", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True)
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=N_STEPS),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(_section(tmp_path), tmp_path))
    return cfg, case, numerics


# (bins, the per-family counts, bytes over every array) of the four items
WANT = {
    # 4 depth bins; east 4 x 180 x 360, north 4 x 181 x 360, down 5 x 180 x 360; outside 3
    "flux": (843840, "east 259200, north 260640, down 324000", 8 * (843840 + 3)),
    # 2 scalar bins; north 2 x 5 x 4; outside 1
    "sec": (40, None, 8 * (40 + 1)),
    # 4 depth bins at the crossing; east 4 x 90 x 180 (full turn), north 4 x 91 x 180; outside 2
    "gfz": (130320, "east 64800, north 65520", 8 * (130320 + 2)),
    # no vertical axis; east 90 x 180; outside 1
    "plain": (16200, None, 8 * (16200 + 1)),
}


def _bins_text(name):
    bins, parts, _nbytes = WANT[name]
    return f"{bins} bins" + (f" ({parts})" if parts else "")


def _bytes_text(nbytes):
    return format_bytes(nbytes) + (f" ({nbytes} B)" if nbytes >= 2 ** 10 else "")


def test_kelp_info_lines_of_face_transports_items(tmp_path):
    cfg, case, _numerics = _config_and_case(tmp_path)
    lines = info_lines(cfg, case.ds)
    desc = {
        "flux": "grid g1 180 x 360 (full turn), vertical 4 depth bins (walk), "
                "faces east north down",
        "sec": "grid r 4 x 4 (regional), vertical thetao 2 bins (at the crossing), faces north",
        "gfz": "grid gf 90 x 180 (full turn), vertical 4 depth bins (at the crossing), "
               "faces east north",
        "plain": "grid gf 90 x 180 (full turn), no vertical axis, faces east",
    }
    for name, d in desc.items():
        (line,) = [ln for ln in lines if ln.lstrip().startswith(f"item {name} ")]
        assert line == (f"    item {name} (face_transports, by []): {d}, {_bins_text(name)}, "
                        f"{_bytes_text(WANT[name][2])}"), line


def test_summary_prints_the_bins_of_kelp_info(tmp_path):
    cfg, case, numerics = _config_and_case(tmp_path)
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=2, planned_steps=N_STEPS,
                                 particle_offset=0)
    assert stats.item("flux").primary_array == ("east", "north", "down")
    init = make_state(np.array([5.0, 5.2]), np.array([5.0, 5.2]), np.array([20.0, 20.0]))
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=4, on_exhausted="stop", temporal_interp=True,
                    dt=float(case.file_dt), direction=1, start_step_i=0, n_steps=N_STEPS,
                    particle_offset=0, realization_id=0)
    summary = stats.summary_lines()
    for name, (_bins, _parts, nbytes) in WANT.items():
        (line,) = [ln for ln in summary if ln.lstrip().startswith(f"{name} (face_transports")]
        assert line == (f"    {name} (face_transports, by []): {_bins_text(name)}, "
                        f"{format_bytes(nbytes)}"), line


def test_a_grid_near_the_full_turn_tolerance_is_classified_as_the_run_does(tmp_path):
    # stop - start = 359.9999997 is within 1e-9 * 360 of a full turn, but the run's last
    # edge, start + 360 steps = 359.9999995, is not: the run's grid is regional (361 east
    # edges), and kelp info must say so with the same bins and bytes
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=float(case.file_dt), integrator="euler", temporal_interp=True)
    section = {"grids": {"gx": {"lonlat": {"lon": [0.0, 359.9999997, 0.9999999986111111],
                                           "lat": [4.0, 6.0, 1.0]}}},
               "items": [{"name": "near", "type": "face_transports", "grid": "gx",
                          "faces": ["east", "north"]}]}
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=N_STEPS),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(section, tmp_path))
    stats = build_statistics_set(cfg, case.mesh, case.ds, n_particles=1, planned_steps=N_STEPS,
                                 particle_offset=0)
    assert not stats.inputs.grids["gx"].full_turn
    nbytes = 8 * (1802 + 2)                       # east 2 x 361, north 3 x 360, outside 2
    (line,) = [ln for ln in info_lines(cfg, case.ds) if ln.lstrip().startswith("item near ")]
    assert line == ("    item near (face_transports, by []): grid gx 2 x 360 (regional), "
                    "no vertical axis, faces east north, 1802 bins (east 722, north 1080), "
                    f"{_bytes_text(nbytes)}"), line
    init = make_state(np.array([5.0]), np.array([5.0]))
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                    n_time_total=4, on_exhausted="stop", temporal_interp=True,
                    dt=float(case.file_dt), direction=1, start_step_i=0, n_steps=N_STEPS,
                    particle_offset=0, realization_id=0)
    (sline,) = [ln for ln in stats.summary_lines() if ln.lstrip().startswith("near (")]
    assert sline == ("    near (face_transports, by []): 1802 bins (east 722, north 1080), "
                     f"{format_bytes(nbytes)}"), sline
