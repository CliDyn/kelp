"""Face transports and the first line reached against an every-step oracle.

Each case runs the tracker once with a statistics set and a trajectory file
written at every step (``output_freq: 1``) and recomputes, from the
trajectory records alone, every dense array of the ``face_transports`` items
and the first-line columns, dense arrays and weight twins of the
``crossings`` items with ``first_of_set`` (``tests/_stats_oracle.py``): the
edge counts of both step ends, the crossed lines sorted by ``(frac, family,
line)``, the walk from the start cell, and the first hit as the particle's
first crossing row in ``(g, ordinal)`` order.

* ``dim2`` forward and backward: the flat 2-D case with node velocities that
  carry the particles east and north (west and south backward), a scalar
  vertical axis from ``thetao`` with a NaN node in the particles' way, a
  regional grid smaller than the mesh (faces outside it go to ``outside``),
  a full-turn grid, ``by`` keys window, class and group, signed weights;
* ``dim3`` forward, and backward with delayed release and beaching: the
  walk's depth bin with ``down``, the interpolated depth without it, a
  scalar axis, face subsets, cohorts, a line with a depth range, age bins
  that a late first crossing falls outside of;
* ``lattice``: particles released on grid corners and edges of a grid whose
  edges are binary fractions, z on depth edges, in a uniform flow toward the
  smaller coordinates, so steps start on two or three lines at once (the
  order east, north, down is fixed by the rule, not by the cell identity);
* ``rotated``: the 3-D case on a rotated mesh, built so that every step end
  lies at least 1e-6 degrees from every grid line of an item and every two
  lines of a step at least 1e-6 apart in ``frac`` (asserted first); its
  scalar samples are checked against the analytic field.

Unrotated cases compare every integer exactly and ``first_hit_frac`` bit for
bit; the rotated case compares the integers exactly and ``first_hit_frac``
to 1e-6.
"""
from __future__ import annotations

import dataclasses
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import BeachingConfig, MeshConfig, ModeConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from tests import _stats_oracle as O
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

W_QUANTUM = 0.25
#: Linear thetao of the rotated case: ``a0 + a_lon (lon - 5) + a_lat (lat - 5) + a_z z + a_t t``.
ROT_THETAO = (10.0, 0.4, 0.5, -0.01, 5.0e-5)
ROT_U, ROT_V = 1.0, 0.25
ROT_W_AMP, ROT_W_PERIOD_S = 3.0e-3, 8.0 * 3600.0
#: Smallest distance of a rotated step end from a grid line (degrees, metres
#: for depth), of two lines of one step in frac, and of an interpolated
#: vertical value from a bin edge.
ROT_MARGIN = 1e-6


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def _weights(n: int) -> np.ndarray:
    """Signed raw weights: a zero, a negative weight, a weight half a quantum
    above an even number of quanta, the rest positive."""
    w = 0.25 + 0.5 * (np.arange(n) % 5)
    w[1] = -0.75
    w[2] = 0.0
    if n > 3:
        w[3] = 2.125
    return w


def _write_groups(path: Path, n: int) -> str:
    idx = np.arange(int(n), dtype=np.int32)
    xr.Dataset({"particle": ("row", idx),
                "grp": ("row", (10 + (idx * 7) % 3).astype(np.int32))}).to_netcdf(
        path, engine="scipy")
    return str(path)


def _state(lon, lat, z=None, rel=None, mesh=None):
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    rel = np.zeros(lon.size, dtype=np.int32) if rel is None else np.asarray(rel, dtype=np.int32)
    if z is None:
        init = make_state(lon, lat)
    else:
        from tests._gen_golden_3d import _init_state
        init = _init_state(mesh, lon, lat, np.asarray(z, dtype=np.float64))
    return init.replace(release_step=rel,
                        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
                        failure_reason=np.zeros(lon.size, dtype=np.int8))


def _section_2d(tmp: Path, n: int) -> dict:
    lines = [{"name": f"m{k}", "coords": [[x, 3.2], [x + 0.03, 6.8]]}
             for k, x in enumerate((4.4137, 4.8291, 5.2613, 5.6871, 4.8411))]
    return {
        "grids": {"reg": {"lonlat": {"lon": [3.9, 6.1, 0.1], "lat": [3.9, 6.1, 0.1]}},
                  "full": {"lonlat": {"lon": [-180.0, 180.0, 0.2], "lat": [2.0, 8.0, 0.2]}}},
        "windows": {"h3": {"every_days": 0.125}},
        "variables": ["thetao"],
        "weights": {"quantum": W_QUANTUM},
        "classes": {"count": 3, "seed": 20261207},
        "groups": {"file": _write_groups(tmp / "groups.nc", n), "var": "grp"},
        "items": [
            {"name": "ft_scalar", "type": "face_transports", "grid": "reg",
             "faces": ["east", "north"], "by": ["window", "class"], "window": "h3",
             "vertical": {"variable": "thetao", "edges": [9.0, 9.5, 10.0, 10.5, 11.0]},
             "weighted": True},
            {"name": "ft_full", "type": "face_transports", "grid": "full", "by": ["group"]},
            {"name": "ft_north", "type": "face_transports", "grid": "reg", "faces": ["north"]},
            {"name": "cx_first", "type": "crossings", "max_piece_km": 1000.0, "by": ["line", "direction", "window"],
             "window": "h3", "per_particle": True, "first_of_set": True, "weighted": True,
             "lines": {"inline": lines}},
            {"name": "cx_alone", "type": "crossings", "max_piece_km": 1000.0, "by": ["class"], "first_of_set": True,
             "lines": {"inline": lines[1:3]}},
        ],
    }


def _case_2d(tmp: Path, direction: int) -> dict:
    case = synth.case_2d(n_time=24, calendar="proleptic_gregorian", scalars=True,
                         node_velocity=True)
    ds = case.ds.copy(deep=True)
    lon_n = np.asarray(case.mesh.nodes_lon)
    lat_n = np.asarray(case.mesh.nodes_lat)
    t = np.arange(24, dtype=np.float64)[:, None]
    ds["unod"][:] = 0.9 + 0.1 * (lat_n[None, :] - 5.0) + 0.05 * np.sin(t / 3.0)
    ds["vnod"][:] = 0.45 - 0.1 * (lon_n[None, :] - 5.0) + 0.0 * t
    nan_node = int(np.flatnonzero((lon_n == 5.0) & (lat_n == 5.0))[0])
    ds["thetao"][:, nan_node] = np.nan
    case = dataclasses.replace(case, ds=ds)
    seeds = [(4.0313, 4.1171), (4.2271, 4.6693), (4.4519, 5.2237), (4.6123, 5.8119),
             (4.7377, 3.7713), (4.9311, 4.9563), (5.1093, 4.4387), (5.2851, 5.4429),
             (5.4719, 6.0417), (5.6233, 4.2791), (5.8137, 5.0911), (3.9521, 6.2337),
             (6.8517, 4.6511), (3.1917, 5.3313), (5.0211, 5.1179), (4.7911, 5.0313)]
    lon, lat = (np.array(c) for c in zip(*seeds))
    init = _state(lon, lat)
    numerics = NumericsConfig(dt=3600.0, integrator="rk2", uv_interp="barycentric",
                              temporal_interp=True, output_freq=1)
    return dict(case=case, init=init, numerics=numerics, n_steps=16, direction=direction,
                three_d=False, section=_section_2d(tmp, lon.size))


def _section_3d(tmp: Path, n: int, *, delayed: bool) -> dict:
    lines = [{"name": "a", "coords": [[4.6113, 4.1], [4.6513, 5.9]]},
             {"name": "b", "coords": [[4.9217, 4.1], [4.8817, 5.9]], "depth_range": [20.0, 40.0]},
             {"name": "c", "coords": [[5.2731, 4.1], [5.3031, 5.9]]}]
    coh_by = ["cohort"] if delayed else []
    sec = {
        "grids": {"reg": {"lonlat": {"lon": [4.2, 5.8, 0.05], "lat": [4.2, 5.8, 0.05]}},
                  "full": {"lonlat": {"lon": [0.0, 360.0, 0.1], "lat": [3.0, 7.0, 0.1]}}},
        "depth_bins": {"dz": [0.0, 15.0, 30.0, 45.0, 60.0, 90.0]},
        "windows": {"h2": {"every_days": 1.0 / 12.0}},
        "age_bins": {"young": {"every_days": 0.0625, "max_days": 0.1875}},
        "variables": ["thetao"],
        "weights": {"quantum": W_QUANTUM},
        "classes": {"count": 4, "seed": 77},
        "groups": {"file": _write_groups(tmp / "groups.nc", n), "var": "grp"},
        "items": [
            {"name": "ft_walk", "type": "face_transports", "grid": "reg",
             "faces": ["east", "north", "down"], "vertical": {"depth_bins": "dz"},
             "by": ["window"] + coh_by, "window": "h2", "weighted": True},
            {"name": "ft_depth", "type": "face_transports", "grid": "reg",
             "vertical": {"depth_bins": "dz"}, "by": ["class"]},
            {"name": "ft_scalar", "type": "face_transports", "grid": "full",
             "vertical": {"variable": "thetao", "edges": [9.0, 9.4, 9.8, 10.2, 10.6]},
             "by": ["group"], "weighted": True},
            {"name": "ft_east_down", "type": "face_transports", "grid": "reg",
             "faces": ["down", "east"], "vertical": {"depth_bins": "dz"}},
            {"name": "cx_first", "type": "crossings", "max_piece_km": 1000.0, "by": ["line", "direction", "window"],
             "window": "h2", "per_particle": True, "first_of_set": True, "weighted": True,
             "lines": {"inline": lines}},
            {"name": "cx_age", "type": "crossings", "max_piece_km": 1000.0, "by": ["age", "line"] + coh_by,
             "age_bins": "young", "first_of_set": True, "weighted": True,
             "lines": {"inline": lines}},
        ],
    }
    if delayed:
        sec["cohorts"] = {"by": ["release_time", "release_depth"],
                          "release_depth": {"edges_m": [0.0, 35.0, 70.0]}}
    return sec


def _case_3d(tmp: Path, direction: int, *, delayed: bool, beaching: bool) -> dict:
    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0] * 3

    def depth_fn(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        if beaching:
            d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d

    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth_fn,
                         calendar="proleptic_gregorian", scalars=True, node_velocity=True)
    ds = case.ds.copy(deep=True)
    lon_n = np.asarray(case.mesh.nodes_lon)[None, None, :]
    lat_n = np.asarray(case.mesh.nodes_lat)[None, None, :]
    t = np.arange(len(eta), dtype=np.float64)[:, None, None]
    ds["unod"][:] = 0.6 + 0.1 * (lat_n - 5.0) + 0.05 * np.cos(t / 4.0)
    ds["vnod"][:] = 0.3 - 0.1 * (lon_n - 5.0) + 0.0 * t
    ds["w"][:] = 2.5e-3 * np.cos(2.0 * np.pi * t / 10.0) + 0.0 * lon_n
    case = dataclasses.replace(case, ds=ds)
    seeds = [(4.3517, 4.4113, 31.3, 0), (4.4831, 4.9217, 38.7, 3), (4.6219, 5.3311, 27.9, 6),
             (4.7713, 4.6619, 44.1, 0), (4.9137, 5.1523, 16.3, 3), (5.0611, 4.3517, 52.7, 0),
             (5.1919, 5.5713, 33.1, 6), (5.3317, 4.8811, 29.3, 0), (5.4511, 4.6317, 0.4, 0),
             (5.4613, 5.3419, 0.5, 3), (5.9611, 4.4413, 15.2, 0), (4.0413, 4.4719, 15.3, 0),
             (4.5311, 5.7417, 72.1, 6), (5.6111, 5.1813, 41.7, 0), (4.2113, 4.1813, 22.2, 0)]
    lon, lat, z, rel_d = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel_d.astype(np.int32) if delayed else None
    init = _state(lon, lat, z, rel, mesh=case.mesh)
    beach = (BeachingConfig(enabled=True, criteria=["depth", "stochastic"], depth_min=0.3,
                            use_eta=True, t_beach=7200.0, resuspension="auto_or_stochastic",
                            t_resuspend=5400.0, min_wet_steps=1, seed=4242)
             if beaching else BeachingConfig(enabled=False))
    numerics = NumericsConfig(dt=1800.0, integrator="rk2", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True, beaching=beach,
                              output_freq=1)
    return dict(case=case, init=init, numerics=numerics, n_steps=24, direction=direction,
                three_d=True, section=_section_3d(tmp, lon.size, delayed=delayed))


#: The lattice grid: edges 4.25 + k / 8 (binary fractions, exact).
LAT_STEP = 0.125


def _case_lattice(tmp: Path) -> dict:
    case = synth.case_3d(n_time=24, calendar="proleptic_gregorian", scalars=True,
                         node_velocity=True)
    ds = case.ds.copy(deep=True)
    ds["unod"][:] = -0.5
    ds["vnod"][:] = -0.5
    ds["w"][:] = 1.0e-3                      # positive up: the depth decreases
    case = dataclasses.replace(case, ds=ds)
    seeds = []
    k = 0
    for x in (4.75, 4.875, 5.0, 5.125, 5.25, 5.375):
        for y in (4.75, 5.0, 5.25, 5.5):
            # corners in lon-lat; every third one also on a depth edge
            z = (30.0, 45.0, 37.3)[k % 3]
            seeds.append((x, y, z))
            k += 1
    seeds += [(5.0, 4.8131, 22.7), (4.9311, 5.125, 22.7), (5.5, 5.0, 33.3),
              (5.6631, 5.2117, 45.0)]          # on one line each
    lon, lat, z = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    init = _state(lon, lat, z, None, mesh=case.mesh)
    numerics = NumericsConfig(dt=1800.0, integrator="rk2", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True, output_freq=1)
    lines = [{"name": "on_edge", "coords": [[4.875, 4.1], [4.875, 5.9]]},
             {"name": "off", "coords": [[5.0613, 4.1], [5.0313, 5.9]]}]
    section = {
        "grids": {"lat8": {"lonlat": {"lon": [4.25, 5.75, LAT_STEP], "lat": [4.25, 5.75, LAT_STEP]}},
                  "full8": {"lonlat": {"lon": [-180.0, 180.0, LAT_STEP], "lat": [4.0, 6.0, LAT_STEP]}}},
        "depth_bins": {"dz": [0.0, 15.0, 30.0, 45.0, 60.0, 90.0]},
        "windows": {"h1": {"every_days": 1.0 / 24.0}},
        "weights": {"quantum": W_QUANTUM},
        "items": [
            {"name": "ft_walk", "type": "face_transports", "grid": "lat8",
             "faces": ["east", "north", "down"], "vertical": {"depth_bins": "dz"},
             "by": ["window"], "window": "h1", "weighted": True},
            {"name": "ft_depth", "type": "face_transports", "grid": "full8",
             "vertical": {"depth_bins": "dz"}},
            {"name": "ft_plain", "type": "face_transports", "grid": "lat8"},
            {"name": "cx_first", "type": "crossings", "max_piece_km": 1000.0, "by": ["line", "direction"],
             "per_particle": True, "first_of_set": True, "weighted": True,
             "lines": {"inline": lines}},
        ],
    }
    return dict(case=case, init=init, numerics=numerics, n_steps=12, direction=1,
                three_d=True, section=section)


def _case_rotated(tmp: Path) -> dict:
    from kelp.readers import get_reader
    from kelp.tracking import _maybe_rotate_seeds
    from tests._fesom2_synth import write_meshdiag

    axis = synth.GRID_AXIS.copy()
    nx = axis.size
    gx, gy = np.meshgrid(axis, axis)
    lon_n, lat_n = gx.ravel(), gy.ravel()
    tri = synth._grid_triangles(nx, nx)
    zbar = np.array([0.0, -20.0, -40.0, -60.0, -80.0, -100.0])
    zmid = 0.5 * (np.abs(zbar[:-1]) + np.abs(zbar[1:]))
    nn = lon_n.size
    mp = write_meshdiag(tmp / "rot_mesh.nc", "ugrid", geometry=(lon_n, lat_n, tri + 1),
                        zbar=zbar, zbar_n_bottom=np.full(nn, -100.0))
    n_time, dt = 14, 3600.0
    times = np.arange(n_time, dtype=np.float64) * dt
    w_t = ROT_W_AMP * np.cos(2.0 * np.pi * times / ROT_W_PERIOD_S)
    a0, alon, alat, az, at = ROT_THETAO
    thetao = (a0 + alon * (lon_n[None, None, :] - 5.0) + alat * (lat_n[None, None, :] - 5.0)
              + az * zmid[None, :, None] + at * times[:, None, None])
    dp = tmp / "rot_data.nc"
    xr.Dataset(
        {"unod": (("time", "nz1", "nod2"), np.full((n_time, zmid.size, nn), ROT_U)),
         "vnod": (("time", "nz1", "nod2"), np.full((n_time, zmid.size, nn), ROT_V)),
         "w": (("time", "nz", "nod2"),
               np.broadcast_to(w_t[:, None, None], (n_time, zbar.size, nn)).copy()),
         "ssh": (("time", "nod2"), np.zeros((n_time, nn))),
         "thetao": (("time", "nz1", "nod2"), thetao, {"units": "degC"})},
        coords={"time": ("time", times, {"units": "seconds since 2001-01-31 00:00:00",
                                         "calendar": "proleptic_gregorian"})},
    ).to_netcdf(dp)
    reader = get_reader("fesom2")
    mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(mp), rotation="fesom2"))
    ds = reader.open_dataset(str(dp))
    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="unod", var_v="vnod",
                      var_w="w", var_eta="ssh")
    case = synth.Case(mesh=mesh, ds=ds, reader=reader, mode=mode, file_times=times, file_dt=dt)
    seeds = [(4.1203, 4.1517, 31.0), (4.1231, 4.7013, 39.0), (4.1189, 5.1519, 29.0),
             (4.1247, 5.6511, 41.0), (4.5291, 4.4217, 35.0), (4.5313, 5.4119, 25.0)]
    lon, lat, z = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    init = _maybe_rotate_seeds(_state(lon, lat, z, None, mesh=mesh), mesh)
    numerics = NumericsConfig(dt=dt, integrator="rk2", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True, output_freq=1)
    lines = [{"name": "a", "coords": [[4.2237, 3.6], [4.2237, 6.4]]},
             {"name": "b", "coords": [[4.6491, 3.6], [4.6491, 6.4]]}]
    section = {
        "grids": {"reg": {"lonlat": {"lon": [4.0137, 4.8137, 0.05], "lat": [3.9071, 5.9071, 0.05]}}},
        "depth_bins": {"dz": [0.0, 20.0, 40.0, 60.0]},
        "windows": {"h2": {"every_days": 1.0 / 12.0}},
        "variables": ["thetao"],
        "weights": {"quantum": W_QUANTUM},
        "items": [
            {"name": "ft_walk", "type": "face_transports", "grid": "reg",
             "faces": ["east", "north", "down"], "vertical": {"depth_bins": "dz"},
             "by": ["window"], "window": "h2", "weighted": True},
            {"name": "ft_scalar", "type": "face_transports", "grid": "reg",
             "vertical": {"variable": "thetao", "edges": [9.5, 9.75, 10.0, 10.25]}},
            {"name": "cx_first", "type": "crossings", "max_piece_km": 1000.0, "by": ["line", "direction"],
             "first_of_set": True, "weighted": True, "lines": {"inline": lines}},
        ],
    }
    return dict(case=case, init=init, numerics=numerics, n_steps=5, direction=1,
                three_d=True, section=section)


def _build_case(tmp: Path, spec: dict) -> dict:
    if spec.get("rotated"):
        return _case_rotated(tmp)
    if spec.get("lattice"):
        return _case_lattice(tmp)
    if spec["dim"] == 2:
        return _case_2d(tmp, int(spec["direction"]))
    return _case_3d(tmp, int(spec["direction"]), delayed=bool(spec.get("delayed")),
                    beaching=bool(spec.get("beaching")))


# ---------------------------------------------------------------------------
# Running a case, reading its store
# ---------------------------------------------------------------------------

def _store_view(path: Path, *, verify: bool = True) -> dict:
    from kelp.statistics.store import read_generation
    return {"gen": read_generation(str(path), verify=verify)}


def _run_case(cfg: dict, tmp: Path, *, name: str = "run") -> dict:
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter, load_trajectories

    traj, store = tmp / f"{name}.nc", tmp / f"{name}_stats.zarr"
    dump: List[dict] = []
    case, init, numerics = cfg["case"], cfg["init"], cfg["numerics"]
    direction = int(cfg["direction"])
    weights = _weights(init.n_particles)
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start = 0 if direction > 0 else n_time - 1
    stats = synth.stats_for(cfg["section"], case, tmp, n_particles=init.n_particles,
                            planned_steps=cfg["n_steps"], numerics=numerics,
                            output_path=str(store), particle_weights=weights,
                            sample_dump=dump)
    stats.preflight(state=init, mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=start, file_times=case.file_times,
                    n_time_total=n_time, on_exhausted="stop", temporal_interp=True,
                    dt=float(numerics.dt), direction=direction, start_step_i=0,
                    n_steps=cfg["n_steps"], particle_offset=0, realization_id=0)
    writer = TrajectoryWriter(str(traj), init.n_particles)
    writer.open()
    try:
        run_single_realization(
            case.mesh, case.ds, case.reader, init, mode, numerics, writer=writer,
            start_time_idx=start, n_steps=cfg["n_steps"], n_time_total=n_time, verbose=False,
            checkpoint_freq=0, temporal_interp=True, file_times=case.file_times,
            file_dt=case.file_dt, sim_time_start=None, start_step_i=0, particle_offset=0,
            realization_id=0, stats=stats, sample_vars=list(stats.read_vars()))
    finally:
        writer.close()
    view = _store_view(store)
    attrs = view["gen"]["root_attrs"]
    steps = O.steps_from_records(load_trajectories(str(traj)),
                                 t_g0=float.fromhex(attrs["t_g0_hex"]),
                                 dt=float(attrs["dt"]), direction=int(attrs["direction"]))
    orc = O.oracle(cfg["section"], steps, clock_attrs=attrs, planned_steps=cfg["n_steps"],
                   particle_offset=0, three_d=cfg["three_d"], reason=steps.get("reason1"),
                   particle_weights=weights, samples=dump)
    return dict(store=store, view=view, steps=steps, oracle=orc, attrs=attrs, dump=dump,
                weights=weights)


# ---------------------------------------------------------------------------
# Comparison: names the item, the array, the first index and both values
# ---------------------------------------------------------------------------

def _first_difference(got, want, tol: Optional[float]) -> Optional[Tuple[tuple, Any, Any]]:
    got, want = np.asarray(got), np.asarray(want)
    if got.shape != want.shape:
        return ("shape",), got.shape, want.shape
    if want.dtype.kind == "f":
        g = np.ascontiguousarray(got, dtype=np.float64)
        w = np.ascontiguousarray(want, dtype=np.float64)
        both_nan = np.isnan(g) & np.isnan(w)
        if tol is None:
            same = (g.view(np.int64) == w.view(np.int64)) | both_nan
        else:
            same = (np.abs(g - w) <= tol) | both_nan
    elif want.dtype.kind in "US":
        same = got.astype(str) == want.astype(str)
    else:
        if got.dtype.kind not in "iub":
            return ("dtype",), got.dtype, want.dtype
        same = got.astype(np.int64) == want.astype(np.int64)
    if np.all(same):
        return None
    idx = tuple(int(i) for i in np.argwhere(~np.asarray(same))[0])
    return idx, got[idx], want[idx]


def _check(got, want, label: str, tol: Optional[float] = None) -> None:
    diff = _first_difference(got, want, tol)
    if diff is not None:
        idx, g, w = diff
        raise AssertionError(f"{label}: first difference at index {idx}: store {g!r}, "
                             f"oracle {w!r}")


FRAC_COLUMNS = ("first_hit_frac", "first_frac", "last_frac")


def assert_store_equals_oracle(view: dict, orc: dict, *, frac_tol: Optional[float] = None) -> None:
    """Every dense array, coordinate and per-particle column of the store
    equals the oracle's: integers exactly; floats bit for bit, or the frac
    columns to ``frac_tol`` when given."""
    gen = view["gen"]
    assert sorted(gen["dense"]) == sorted(orc["dense"]), (sorted(gen["dense"]),
                                                          sorted(orc["dense"]))
    for item, arrays in orc["dense"].items():
        assert sorted(gen["dense"][item]) == sorted(arrays), (item, sorted(gen["dense"][item]),
                                                              sorted(arrays))
        for name, (want, dims) in arrays.items():
            got, got_dims = gen["dense"][item][name]
            assert tuple(got_dims) == tuple(dims), (f"{item}.{name}: dims", got_dims, dims)
            _check(got, want, f"{item}.{name}")
        assert sorted(gen["coords"][item]) == sorted(orc["coords"][item]), (
            item, sorted(gen["coords"][item]), sorted(orc["coords"][item]))
        for name, want in orc["coords"][item].items():
            _check(gen["coords"][item][name][0], want, f"{item} coordinate {name}")
    assert sorted(gen["tables"]) == sorted(orc["tables"]), (sorted(gen["tables"]),
                                                            sorted(orc["tables"]))
    for item, cols in orc["tables"].items():
        assert sorted(gen["tables"][item]) == sorted(cols), (item, sorted(gen["tables"][item]),
                                                             sorted(cols))
        for name, want in cols.items():
            tol = frac_tol if name in FRAC_COLUMNS else None
            _check(gen["tables"][item][name][0], want, f"{item} table {name}", tol)


def _assert_item_attrs(cfg: dict, view: dict) -> None:
    """The attributes the rule text fixes: the face items' description of
    their vertical axis and grid, and the first-hit order."""
    attrs = view["gen"]["item_attrs"]
    grids = cfg["section"]["grids"]
    for it in cfg["section"]["items"]:
        a = attrs[it["name"]]
        if it["type"] == "face_transports":
            listed = it.get("faces", ["east", "north"])
            assert list(a["faces"]) == [f for f in O.FACE_FAMILY_NAMES if f in listed], it["name"]
            assert a["measure"] == "signed face crossings", it["name"]
            vert = it.get("vertical")
            want_v = ("none" if vert is None else f"depth_bins:{vert['depth_bins']}"
                      if "depth_bins" in vert else f"variable:{vert['variable']}")
            assert a["vertical"] == want_v, (it["name"], a["vertical"])
            want_from = ("none" if vert is None else "walk" if "down" in listed else "crossing")
            assert a["vertical_from"] == want_from, (it["name"], a["vertical_from"])
            ll = grids[it["grid"]]["lonlat"]
            full = abs((ll["lon"][1] - ll["lon"][0]) - 360.0) <= 1e-9
            assert int(a["lon_full_turn"]) == int(full), it["name"]
        if it["type"] == "crossings" and it.get("first_of_set"):
            assert "first_hit_order" in a and str(a["first_hit_order"]), it["name"]


# ---------------------------------------------------------------------------
# What a case holds: walks with ties, margins of the rotated case
# ---------------------------------------------------------------------------

def _face_items(cfg: dict) -> List[dict]:
    return [it for it in cfg["section"]["items"] if it["type"] == "face_transports"]


def _geometry(cfg: dict, it: dict) -> O.FaceGeometry:
    sec = cfg["section"]
    grid = O._LonLatGrid(sec["grids"][it["grid"]]["lonlat"])
    listed = it.get("faces", ["east", "north"])
    edges = (sec["depth_bins"][it["vertical"]["depth_bins"]] if "down" in listed else None)
    return O.FaceGeometry(grid, edges)


def _walks(cfg: dict, res: dict, it: dict):
    """``(g, p, events)`` of every eligible step of item ``it``."""
    geom = _geometry(cfg, it)
    st = res["steps"]
    n_steps, n_part = st["status1"].shape
    for g in range(n_steps):
        for p in range(n_part):
            if not O._face_eligible(st, g, p):
                continue
            evs = O.face_step_events(geom, *(float(st[k][g, p]) for k in
                                             ("lon0", "lat0", "z0", "lon1", "lat1", "z1")))
            yield g, p, evs


def _tie_counts(cfg: dict, res: dict, it: dict) -> Tuple[int, int]:
    """Steps with at least two lines at one frac, and steps with a meridian,
    a parallel and a depth edge at one frac."""
    two = three = 0
    for _g, _p, evs in _walks(cfg, res, it):
        by_frac: Dict[float, set] = {}
        n_at: Dict[float, int] = {}
        for e in evs:
            by_frac.setdefault(e["frac"], set()).add(e["family"])
            n_at[e["frac"]] = n_at.get(e["frac"], 0) + 1
        if any(n >= 2 for n in n_at.values()):
            two += 1
        if any(len(f) == 3 for f in by_frac.values()):
            three += 1
    return two, three


def _assert_rotated_margins(cfg: dict, res: dict) -> None:
    """Every rotated step end lies at least ROT_MARGIN from every grid line of
    every face item (degrees; metres for depth edges) and from the crossing
    lines; the lines of one step lie ROT_MARGIN apart in frac and away from 0
    and 1; every vertical value at a horizontal event lies ROT_MARGIN from the
    bin edges; every crossing time lies ROT_MARGIN steps from a window edge."""
    sec = cfg["section"]
    st = res["steps"]
    clock = O._Clock(res["attrs"])
    idx = O._SampleIndex(res["dump"], st, np.maximum(st["release_step"], 0))
    width = float(sec["windows"]["h2"]["every_days"]) * 86400.0
    n_events = 0
    for it in _face_items(cfg):
        geom = _geometry(cfg, it)
        lon_lines = np.asarray(geom.lon_edges)
        lat_lines = np.asarray(geom.lat_edges)
        z_lines = np.asarray(sec["depth_bins"]["dz"])
        vert = it.get("vertical")
        for g, p, evs in _walks(cfg, res, it):
            for k in ("0", "1"):
                lon, lat, z = (float(st[c + k][g, p]) for c in ("lon", "lat", "z"))
                assert np.min(np.abs([O.wrap180(lon - x) for x in lon_lines])) >= ROT_MARGIN
                assert np.min(np.abs(lat - lat_lines)) >= ROT_MARGIN, (g, p, lat)
                assert np.min(np.abs(z - z_lines)) >= ROT_MARGIN, (g, p, z)
            fr = sorted(e["frac"] for e in evs)
            for a, b in zip(fr, fr[1:]):
                assert b - a >= ROT_MARGIN, (it["name"], g, p, fr)
            for f in fr:
                assert ROT_MARGIN <= f <= 1.0 - ROT_MARGIN, (it["name"], g, p, f)
                t = clock.time(g, f) - clock.t_g0
                assert abs(t / width - round(t / width)) * width >= ROT_MARGIN * clock.dt
            n_events += len(evs)
            if vert is None:
                continue
            z0, z1 = float(st["z0"][g, p]), float(st["z1"][g, p])
            for e in evs:
                if e["family"] == 2:
                    continue
                if "depth_bins" in vert:
                    x, edges = O._event_property(z0, z1, e["frac"]), z_lines
                else:
                    x = O._event_property(idx.get(vert["variable"], "start", g, p),
                                          idx.get(vert["variable"], "end", g, p), e["frac"])
                    edges = np.asarray(vert["edges"])
                assert np.min(np.abs(x - edges)) >= ROT_MARGIN, (it["name"], g, p, x)
    assert n_events > 0
    xs = [ln["coords"][0][0] for it in sec["items"] if it["type"] == "crossings"
          for ln in it["lines"]["inline"]]
    alive = st["status1"] == ALIVE
    for x in xs:
        assert np.min(np.abs(st["lon1"][alive] - x)) >= 1e-3, x
        assert np.min(np.abs(st["lon0"][alive] - x)) >= 1e-3, x


def _assert_rotated_analytic_samples(res: dict) -> None:
    """The dumped thetao of the rotated run is the analytic field at the
    record position and time (a time or position offset shows here)."""
    attrs = res["attrs"]
    t_g0, dt = float.fromhex(attrs["t_g0_hex"]), float(attrs["dt"])
    direction = int(attrs["direction"])
    st = res["steps"]
    a0, alon, alat, az, at = ROT_THETAO
    checked = 0
    for rec in res["dump"]:
        if str(rec["quantity"]) != "thetao":
            continue
        g, k = int(rec["g"]), ("0" if rec["where"] == "start" else "1")
        t = t_g0 + (g + (0 if k == "0" else 1)) * dt * direction
        p = np.asarray(rec["index"])
        want = (a0 + alon * (st["lon" + k][g, p] - 5.0) + alat * (st["lat" + k][g, p] - 5.0)
                + az * st["z" + k][g, p] + at * t)
        np.testing.assert_allclose(np.asarray(rec["value"], dtype=np.float64), want,
                                   rtol=0.0, atol=1e-3, err_msg=f"thetao at step {g} {k}")
        checked += p.size
    assert checked > 0


# ---------------------------------------------------------------------------
# The runs
# ---------------------------------------------------------------------------

CASES = [
    pytest.param(dict(dim=2, direction=+1), id="dim2_fwd"),
    pytest.param(dict(dim=2, direction=-1), id="dim2_bwd"),
    pytest.param(dict(dim=3, direction=+1), id="dim3_fwd"),
    pytest.param(dict(dim=3, direction=-1, delayed=True, beaching=True),
                 id="dim3_bwd_delayed_beaching"),
    pytest.param(dict(dim=3, direction=+1, lattice=True), id="dim3_fwd_lattice"),
    pytest.param(dict(dim=3, direction=+1, rotated=True), id="dim3_fwd_rotated"),
]


def _nonzero(gen: dict, item: str, name: str) -> int:
    return int(np.count_nonzero(np.asarray(gen["dense"][item][name][0])))


pytestmark = pytest.mark.filterwarnings("ignore:statistics.groups:RuntimeWarning")


@pytest.mark.parametrize("case", CASES)
def test_store_equals_the_oracle(case, tmp_path):
    cfg = _build_case(tmp_path, case)
    try:
        res = _run_case(cfg, tmp_path)
    finally:
        if case.get("rotated"):
            cfg["case"].ds.close()
    gen = res["view"]["gen"]
    rotated = bool(case.get("rotated"))
    if rotated:
        _assert_rotated_margins(cfg, res)
        _assert_rotated_analytic_samples(res)
    if case.get("lattice"):
        two, three = _tie_counts(cfg, res, next(i for i in _face_items(cfg)
                                                if i["name"] == "ft_walk"))
        assert two >= 20, two
        assert three >= 5, three

    assert_store_equals_oracle(res["view"], res["oracle"], frac_tol=1e-6 if rotated else None)
    _assert_item_attrs(cfg, res["view"])

    # the compared numbers are not empty
    for it in _face_items(cfg):
        for fam in it.get("faces", ["east", "north"]):
            assert _nonzero(gen, it["name"], fam) > 0, (it["name"], fam)
    tab = res["oracle"]["tables"]["cx_first"]
    assert int((tab["first_hit_g"] >= 0).sum()) > 0
    assert int((tab["first_hit_g"] < 0).sum()) > 0 or rotated
    for it in cfg["section"]["items"]:
        if it["type"] == "crossings" and it.get("first_of_set"):
            d = res["oracle"]["dense"][it["name"]]
            n_hit = int((res["oracle"]["tables"][it["name"]]["first_hit_g"] >= 0).sum())
            assert int(d["first_hit"][0].sum()) + int(d["first_hit_outside"][0]) == n_hit
    if not cfg["three_d"]:
        # two lines close together: some particles cross more than one line
        assert int(res["oracle"]["dense"]["cx_first"]["count"][0].sum()) > int(
            (tab["first_hit_g"] >= 0).sum())
    if not rotated and not case.get("lattice"):
        # faces outside the regional grid and crossings without a bin occur
        assert int(gen["dense"]["ft_depth" if cfg["three_d"] else "ft_scalar"]
                   ["outside"][0].sum()) > 0
    if cfg["three_d"] and not rotated and not case.get("lattice"):
        assert int(res["oracle"]["dense"]["cx_age"]["first_hit_outside"][0]) > 0


def test_lattice_case_holds_corner_steps_that_random_cases_never_meet(tmp_path):
    """The lattice case starts many steps on two or three lines at once; the
    random 3-D case has no step with two lines at one frac."""
    (tmp_path / "lat").mkdir()
    cfg = _build_case(tmp_path / "lat", dict(dim=3, direction=1, lattice=True))
    res = _run_case(cfg, tmp_path / "lat")
    it = next(i for i in _face_items(cfg) if i["name"] == "ft_walk")
    two, three = _tie_counts(cfg, res, it)
    assert two >= 20 and three >= 5, (two, three)
    (tmp_path / "rnd").mkdir()
    cfg_r = _build_case(tmp_path / "rnd", dict(dim=3, direction=1))
    res_r = _run_case(cfg_r, tmp_path / "rnd")
    for it_r in _face_items(cfg_r):
        assert _tie_counts(cfg_r, res_r, it_r) == (0, 0), it_r["name"]


def test_dump_is_what_the_oracle_needs(tmp_path):
    """Every (particle, step) with a horizontal face event of an item with a
    scalar axis has its start and end sample in the dump, and only those
    particles are sampled for that scalar."""
    cfg = _build_case(tmp_path, dict(dim=2, direction=1))
    sec = cfg["section"]
    sec["items"] = [it for it in sec["items"] if it["name"] == "ft_scalar"]
    res = _run_case(cfg, tmp_path)
    it = sec["items"][0]
    need = set()
    for g, p, evs in _walks(cfg, res, it):
        if any(e["family"] < 2 for e in evs):
            need.add((g, p))
    assert len(need) > 0
    have = {"start": set(), "end": set()}
    for rec in res["dump"]:
        if str(rec["quantity"]) != "thetao":
            continue
        for p in np.asarray(rec["index"]).tolist():
            have[str(rec["where"])].add((int(rec["g"]), int(p)))
    for where in ("start", "end"):
        assert need <= have[where], (where, sorted(need - have[where])[:5])
        assert have[where] <= need, (where, sorted(have[where] - need)[:5])


def test_oracle_rejects_a_wrong_store(tmp_path):
    """One face count changed in a copy of the store: the comparison names
    the item, the array and the index."""
    import zarr

    cfg = _build_case(tmp_path, dict(dim=2, direction=1))
    res = _run_case(cfg, tmp_path)
    assert_store_equals_oracle(res["view"], res["oracle"])
    bad = tmp_path / "wrong_stats.zarr"
    shutil.copytree(res["store"], bad)
    root = zarr.open_group(str(bad), mode="r+")
    gens = sorted(k for k in root.group_keys() if k.startswith("gen_"))
    arr = root[f"{gens[-1]}/dense/ft_scalar/north"]
    data = np.asarray(arr[...])
    flat = data.ravel()
    k = int(np.flatnonzero(flat != 0)[0])
    flat[k] += 1
    arr[...] = flat.reshape(data.shape)
    where = tuple(int(i) for i in np.unravel_index(k, data.shape))
    with pytest.raises(AssertionError, match=rf"ft_scalar\.north: first difference at index "
                                             rf"{re_tuple(where)}"):
        assert_store_equals_oracle(_store_view(bad, verify=False), res["oracle"])


def re_tuple(t: tuple) -> str:
    import re
    return re.escape(str(t))
