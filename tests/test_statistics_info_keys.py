"""Memory estimate, run summary lines, and ``kelp info`` for the extended statistics items.

Verifies:
- A format-1 configuration keeps its exact memory estimate list and summary lines
  (no ``sampler scratch`` or ``resident snapshots`` entry when zero).
- ``field_events`` accounts for bands, done bits and the pending buffer at capacity
  in ``particle state`` (and ``checkpoint copies``), and the pending lookup plus
  ``F1`` scratch in ``scratch``; ``sums`` and stream-only ``field_events`` report
  their bin counts through ``primary_array``.
- The resident snapshots of ``statistics.variables`` count against
  ``statistics.max_memory_gb`` (refusal naming the part and the key); a variable
  already in ``mode.sample_vars`` is not counted.
- ``kelp info`` prints input shapes and bytes from metadata, ``sums`` bin/array
  counts and quanta, ``field_events`` level/hold/distinct-value/state/row lines,
  ``log_properties`` suffixes, and ``statistics.variables``, without importing the
  tracking loop or the sampler.
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import xarray as xr
import yaml

from tests import _stats_synth as synth


def _write_field(path: Path, lon_edges, lat_edges, *, n_entries: int = 1,
                 dtype=np.float32) -> Path:
    lon0, lon1, dlon = lon_edges
    lat0, lat1, dlat = lat_edges
    nlon = int(round((lon1 - lon0) / dlon))
    nlat = int(round((lat1 - lat0) / dlat))
    lon_c = lon0 + (np.arange(nlon) + 0.5) * dlon
    lat_c = lat0 + (np.arange(nlat) + 0.5) * dlat
    if n_entries == 1:
        data = np.zeros((nlat, nlon), dtype=dtype)
        da = xr.DataArray(data, dims=("lat", "lon"), coords={"lat": lat_c, "lon": lon_c})
    else:
        data = np.zeros((n_entries, nlat, nlon), dtype=dtype)
        da = xr.DataArray(data, dims=("field", "lat", "lon"),
                          coords={"field": np.arange(n_entries), "lat": lat_c, "lon": lon_c})
    xr.Dataset({"f": da}).to_netcdf(path)
    return path


def _write_reference(path: Path, lon_edges, lat_edges, *, n_layers: int = 2) -> Path:
    lon0, lon1, dlon = lon_edges
    lat0, lat1, dlat = lat_edges
    nlon = int(round((lon1 - lon0) / dlon))
    nlat = int(round((lat1 - lat0) / dlat))
    lon_c = lon0 + (np.arange(nlon) + 0.5) * dlon
    lat_c = lat0 + (np.arange(nlat) + 0.5) * dlat
    u = xr.DataArray(np.zeros((n_layers, nlat, nlon), dtype=np.float64),
                     dims=("layer", "lat", "lon"),
                     coords={"layer": np.arange(n_layers), "lat": lat_c, "lon": lon_c})
    v = xr.DataArray(np.zeros((n_layers, nlat, nlon), dtype=np.float64),
                     dims=("layer", "lat", "lon"),
                     coords={"layer": np.arange(n_layers), "lat": lat_c, "lon": lon_c})
    xr.Dataset({"u_ref": u, "v_ref": v}).to_netcdf(path)
    return path


def _seventeen_levels():
    # 17 evenly spaced levels by 0.1; with offsets 0.05, 0.10, 0.15 this yields 39 distinct values.
    return [round(-1.6 + 0.1 * k, 4) for k in range(17)]


def _six_holds():
    return [
        {"offset": 0.05, "days": 7.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.10, "days": 7.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.15, "days": 7.0, "hold": "side", "candidate": "first", "log": True},
        {"offset": 0.05, "days": 3.0, "hold": "offset", "candidate": "any", "log": True},
        {"offset": 0.10, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
        {"offset": 0.15, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
    ]


def _make_large_2d_mesh_config(tmp_path: Path, *, nx: int = 25, ny: int = 25,
                               sample_vars=(), statistics=None):
    """Build a synthetic 2-D FESOM2 mesh + NetCDF dataset with ``nx * ny`` nodes
    and a ``thetao`` scalar variable, written to ``tmp_path``."""
    from kelp.core.config import (AppConfig, DataConfig, MeshConfig, ModeConfig,
                                  NumericsConfig, TimeConfig)
    from kelp.statistics.config import parse_statistics
    from tests._fesom2_synth import write_meshdiag

    tmp_path.mkdir(parents=True, exist_ok=True)
    lon_1d = np.linspace(3.0, 7.0, nx)
    lat_1d = np.linspace(3.0, 7.0, ny)
    gx, gy = np.meshgrid(lon_1d, lat_1d)
    tri = synth._grid_triangles(nx, ny)
    n_nodes = nx * ny
    mesh_path = write_meshdiag(tmp_path / "fesom.mesh.diag.nc", "ugrid",
                               geometry=(gx.ravel(), gy.ravel(), tri + 1))

    n_time = 4
    times = np.arange(n_time, dtype=np.float64) * 3600.0
    nc = tmp_path / "vel.nc"
    xr.Dataset(
        {
            "unod": (("time", "nod2"), np.full((n_time, n_nodes), 0.1, dtype=np.float64)),
            "vnod": (("time", "nod2"), np.zeros((n_time, n_nodes), dtype=np.float64)),
            "ssh": (("time", "nod2"), np.zeros((n_time, n_nodes), dtype=np.float64)),
            "thetao": (("time", "nod2"), np.full((n_time, n_nodes), 12.0, dtype=np.float64),
                       {"units": "degC"}),
        },
        coords={"time": ("time", times, {"units": "seconds since 2020-01-01 00:00:00",
                                         "calendar": "proleptic_gregorian"})},
    ).to_netcdf(nc)

    seeds = tmp_path / "seeds.dat"
    seeds.write_text("5.0 5.0 0.0\n5.2 5.2 0.0\n")

    parsed = (parse_statistics(statistics, tmp_path) if isinstance(statistics, dict)
              else statistics)
    cfg = AppConfig(
        mode=ModeConfig(Fdrift2D=True, Fdrift3D=False, time_dir=1,
                        var_u="unod", var_v="vnod", sample_vars=list(sample_vars)),
        mesh=MeshConfig(type="fesom2", meshpath=str(mesh_path)),
        data=DataConfig(ncinput=str(nc), inicloud=str(seeds),
                        output_path=str(tmp_path / "traj.zarr"),
                        time_averaging="instant"),
        numerics=NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True,
                                uv_interp="barycentric"),
        time=TimeConfig(start_time_idx=0, n_steps=2),
        statistics=parsed,
    )
    return cfg, n_nodes


# ---------------------------------------------------------------------------
# Format-1 estimate and summary are unchanged
# ---------------------------------------------------------------------------

def test_format1_estimate_and_summary_unchanged(tmp_path):
    """For a format-1 section, ``memory_estimate`` (with zero optional parts)
    and ``summary_lines`` stay identical to the golden baseline, with no
    ``sampler scratch`` or ``resident snapshots`` entry."""
    from kelp.statistics.config import memory_estimate, parse_statistics
    from tests import _gen_statistics_golden as gen

    case, init, numerics = gen._case()
    parsed = parse_statistics(gen.SECTION, tmp_path)
    store = tmp_path / "golden_stats.zarr"
    stats = synth.stats_for(parsed, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=gen.N_STEPS, numerics=numerics,
                            output_path=str(store), particle_weights=gen.WEIGHTS)
    stats.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=numerics,
                    ds=case.ds, sim_time_start=None, start_time_idx=0,
                    file_times=case.file_times, n_time_total=gen.N_TIME,
                    on_exhausted="stop", temporal_interp=True, dt=numerics.dt,
                    direction=1, start_step_i=0, n_steps=gen.N_STEPS,
                    particle_offset=0, realization_id=0)

    expected = [
        ("inputs", 3004),
        ("presence.count", 128000),
        ("presence.outside", 8),
        ("presence.weight", 128000),
        ("presence.outside_weight", 8),
        ("strips.count", 64),
        ("strips.outside", 8),
        ("lost.count", 1920),
        ("lost.outside", 8),
        ("sections.count", 32),
        ("sections.outside", 8),
        ("h40.count", 160),
        ("h40.outside", 8),
        ("at_age.count", 256),
        ("at_age.outside", 16),
        ("at_age.ended", 32),
        ("scratch", 1330),
        ("prev_state", 320),
        ("event buffers", 65000000),
        ("particle state", 1360),
        ("checkpoint copies", 259808),
        ("total", 65524350),
        ("write volume", 258528),
    ]
    assert stats.memory == expected
    keys = [k for k, _ in stats.memory]
    assert "sampler scratch" not in keys
    assert "resident snapshots" not in keys

    # Direct call with explicit zero new arguments matches the literal list too
    direct = memory_estimate(
        parsed, n_particles=init.n_particles, shapes=stats.plan.shapes,
        n_generations=1, inputs_bytes=int(stats.inputs.nbytes),
        state_bytes={n: int(it.state_bytes(init.n_particles))
                     for n, it in stats._items.items()},
        row_bytes={"sections": 65}, rotated=False,
        scratch_bytes={n: 0 for n in stats._items},
        sampler_bytes=0, variable_bytes=0,
    )
    assert direct == expected

    got_summary = "\n".join(stats.summary_lines()).replace(str(store), "<store>") + "\n"
    assert got_summary == (gen.DATA / "summary.txt").read_text()


# ---------------------------------------------------------------------------
# field_events and sums memory parts & summary_lines
# ---------------------------------------------------------------------------

def test_field_events_memory_parts(tmp_path):
    """``field_events`` puts bands, done bits and pending buffer at capacity in
    ``particle state`` (and ``checkpoint copies``), and pending lookup plus F1
    scratch in ``scratch``; ``sums`` and stream-only ``field_events`` use
    ``primary_array`` for their bin count."""
    from kelp.core.config import NumericsConfig
    from kelp.core.particles import ParticleState, ParticleStatus

    fpath = _write_field(tmp_path / "f1.nc", (3.0, 7.0, 0.5), (3.0, 7.0, 0.5),
                         n_entries=1, dtype=np.float32)
    case = synth.case_2d(n_time=4, scalars=True)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    p = 1000
    init = ParticleState(
        lon=np.full(p, 5.0), lat=np.full(p, 5.0), z=np.zeros(p),
        status=np.full(p, int(ParticleStatus.ALIVE), dtype=np.int32),
        nearest_node=np.zeros(p, dtype=np.int32),
        u=np.zeros(p), v=np.zeros(p), w=np.zeros(p),
    )

    def _preflight(section):
        st = synth.stats_for(section, case, tmp_path, n_particles=p, planned_steps=4,
                             numerics=num)
        st.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                     sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                     n_time_total=4, on_exhausted="stop", temporal_interp=True, dt=3600.0,
                     direction=1, start_step_i=0, n_steps=4, particle_offset=0,
                     realization_id=0)
        return st

    # 1. P = 1000, 1 entry, 17 levels, 6 holds (4 with T > 0), 2 properties, capacity 1.0
    sec_fe = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "fields": {"eta": {"grid": "g", "file": str(fpath), "var": "f"}},
        "variables": ["thetao", "so"],
        "items": [{
            "name": "fronts", "type": "field_events", "field": "eta",
            "levels": _seventeen_levels(),
            "holds": _six_holds(),
            "by": ["hold", "level", "direction"],
            "log": True,
            "log_properties": ["thetao", "so"],
            "pending_capacity": 1.0,
        }],
    }
    st = _preflight(sec_fe)
    mem = dict(st.memory)
    base = 8 * p                                            # release steps only
    want_fe_state = 6 * p + 17 * p + p * (58 + 16)          # bands, uint8 bits, pending + 2 props
    assert mem["particle state"] - base == want_fe_state
    snapshot = sum(mem[f"fronts.{arr}"] for arr in st.plan.shapes["fronts"])
    assert mem["checkpoint copies"] == base + want_fe_state + snapshot
    # Lookup (4*P + 8*C) + F1 scratch (8*E*P) join the item's binning scratch P*(8 + 4*3)
    want_bin_scratch = p * (8 + 4 * 3)
    want_fe_scratch = (4 * p + 8 * p) + 8 * 1 * p
    assert mem["scratch"] == want_bin_scratch + want_fe_scratch
    assert mem["sampler scratch"] == 8 * 2 * p * 2          # 2 properties, 2 snapshots
    keys = [k for k, _ in st.memory]
    assert mem["total"] == sum(v for _, v in st.memory[:keys.index("total")])
    summary = st.summary_lines()
    assert any("sampler scratch" in ln for ln in summary)

    # 2. log: false with stream: true and 2 properties -> hold rows carry no properties (58 B)
    sec_nolog = {
        "grids": sec_fe["grids"], "fields": sec_fe["fields"], "variables": ["thetao", "so"],
        "items": [{
            "name": "fronts", "type": "field_events", "field": "eta",
            "levels": _seventeen_levels(),
            "holds": _six_holds(),
            "by": ["hold", "level"],
            "log": False,
            "stream": True,
            "log_properties": ["thetao", "so"],
            "pending_capacity": 1.0,
        }],
    }
    mem_nl = dict(_preflight(sec_nolog).memory)
    assert mem_nl["particle state"] - base == 6 * p + 17 * p + p * 58

    # 3. All holds with days: 0 -> C = 0 (no pending buffer, lookup = 4 * P only)
    holds_t0 = [{"offset": 0.05, "days": 0.0, "hold": "side", "candidate": "first", "log": False}]
    sec_t0 = {
        "grids": sec_fe["grids"], "fields": sec_fe["fields"],
        "items": [{
            "name": "fronts", "type": "field_events", "field": "eta",
            "levels": _seventeen_levels(),
            "holds": holds_t0,
            "by": ["hold", "level"],
            "log": False,
        }],
    }
    mem_t0 = dict(_preflight(sec_t0).memory)
    assert mem_t0["particle state"] - base == 6 * p + 17 * p
    assert mem_t0["scratch"] == p * (8 + 4 * 2) + 4 * p + 8 * 1 * p

    # 4. Stream-only field_events -> 0 bins in summary_lines, 0 state, F1 scratch only
    sec_stream = {
        "grids": sec_fe["grids"], "fields": sec_fe["fields"],
        "items": [{
            "name": "fronts", "type": "field_events", "field": "eta",
            "levels": _seventeen_levels(),
            "stream": True,
        }],
    }
    st_stream = _preflight(sec_stream)
    mem_st = dict(st_stream.memory)
    assert mem_st["particle state"] == base
    assert mem_st["scratch"] == p * 8 + 8 * 1 * p
    assert any("fronts (field_events, by []): 0 bins, 0 B" in ln
               for ln in st_stream.summary_lines())

    # 5. sums -> primary_array == "n" (64 bins, not sum of all arrays), scratch & sampler scratch
    sec_sums = {
        "grids": sec_fe["grids"],
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 40.0}},
        "items": [{
            "name": "vel", "type": "sums", "grid": "g", "by": ["cell"],
            "quantities": ["u", "thetao"], "products": [["u", "thetao"]],
        }],
    }
    st_sums = _preflight(sec_sums)
    mem_sums = dict(st_sums.memory)
    assert mem_sums["sampler scratch"] == 8 * 2 * p * 2
    assert mem_sums["scratch"] == p * (8 + 4 * 1) + 8 * 2 * p
    sum_lines = st_sums.summary_lines()
    assert any("vel (sums, by [cell]): 64 bins," in ln for ln in sum_lines), sum_lines


# ---------------------------------------------------------------------------
# Resident snapshots of statistics.variables count against max_memory_gb
# ---------------------------------------------------------------------------

def test_resident_snapshots_count_against_the_cap(tmp_path, capsys):
    """Two resident snapshots per scalar added by ``statistics.variables`` count
    against ``statistics.max_memory_gb`` (refusal names the part and the key);
    a variable already in ``mode.sample_vars`` is not counted."""
    from kelp.tracking import run_tracking

    grid = {"g": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}}
    base_stats = {
        "grids": grid,
        "variables": ["thetao"],
        "max_memory_gb": 6000.0 / (2 ** 30),         # 6000 B: fits without resident snapshots, not with 10000 B
        "items": [{"name": "n", "type": "counts", "grid": "g", "by": ["cell"]}],
    }

    # 1. thetao NOT in mode.sample_vars: 2 snapshots * 625 * 8 B = 10000 B -> refused
    cfg_refused, n_nodes = _make_large_2d_mesh_config(
        tmp_path / "refused", nx=25, ny=25, sample_vars=[], statistics=base_stats)
    assert n_nodes == 625
    with pytest.raises(ValueError) as exc_info:
        run_tracking(cfg_refused, verbose=False)
    msg = str(exc_info.value)
    assert msg.startswith("statistics.max_memory_gb:"), msg
    assert "resident snapshots" in msg and "of statistics.variables" in msg, msg
    assert f"{2 * 8 * n_nodes} B" in msg and "thetao" in msg, msg

    # 2. thetao ALREADY in mode.sample_vars: not counted -> same cap passes
    cfg_shared, _ = _make_large_2d_mesh_config(
        tmp_path / "shared", nx=25, ny=25, sample_vars=["thetao"], statistics=base_stats)
    with contextlib.redirect_stdout(io.StringIO()):
        run_tracking(cfg_shared, verbose=False)

    # 3. With a larger cap and thetao added by statistics: summary prints resident snapshots
    big_stats = dict(base_stats, max_memory_gb=1.0)
    cfg_ok, _ = _make_large_2d_mesh_config(
        tmp_path / "ok", nx=25, ny=25, sample_vars=[], statistics=big_stats)
    capsys.readouterr()
    run_tracking(cfg_ok, verbose=False)
    out = capsys.readouterr().out
    assert "resident snapshots" in out, out


# ---------------------------------------------------------------------------
# kelp info lines and import isolation
# ---------------------------------------------------------------------------

def _full_info_yaml(tmp_path: Path) -> Tuple[Path, object]:
    """Write a synthetic 3-D config with fields, references, variables, sums,
    field_events (with holds + stream-only), crossings and horizon_crossings
    with ``log_properties``."""
    from kelp.core.config import load_config
    from tests._fesom2_synth import write_meshdiag

    tmp_path.mkdir(parents=True, exist_ok=True)
    nx = synth.GRID_AXIS.size
    gx, gy = np.meshgrid(synth.GRID_AXIS, synth.GRID_AXIS)
    tri = synth._grid_triangles(nx, nx)
    n_nodes = nx * nx
    mesh_path = write_meshdiag(tmp_path / "fesom.mesh.diag.nc", "ugrid",
                               geometry=(gx.ravel(), gy.ravel(), tri + 1))

    with xr.open_dataset(mesh_path) as mds:
        n_lev = int(mds.sizes["nz"])
    n_time = 4
    times = np.arange(n_time, dtype=np.float64) * 3600.0
    t_attrs = {"units": "seconds since 2020-01-01 00:00:00", "calendar": "proleptic_gregorian"}
    nc = tmp_path / "vel3d.nc"
    xr.Dataset(
        {
            "unod": (("time", "nz1", "nod2"), np.zeros((n_time, n_lev - 1, n_nodes))),
            "vnod": (("time", "nz1", "nod2"), np.zeros((n_time, n_lev - 1, n_nodes))),
            "w": (("time", "nz", "nod2"), np.zeros((n_time, n_lev, n_nodes))),
            "ssh": (("time", "nod2"), np.zeros((n_time, n_nodes))),
            "thetao": (("time", "nz1", "nod2"), np.zeros((n_time, n_lev - 1, n_nodes))),
            "so": (("time", "nz1", "nod2"), np.zeros((n_time, n_lev - 1, n_nodes))),
        },
        coords={"time": ("time", times, t_attrs)},
    ).to_netcdf(nc)

    seeds = tmp_path / "seeds.dat"
    seeds.write_text("5.0 5.0 10.0\n5.2 5.2 20.0\n")

    fpath = _write_field(tmp_path / "ssh_mean.nc", (3.0, 8.0, 0.25), (3.0, 5.5, 0.25),
                         n_entries=1, dtype=np.float32)       # 1 x 10 x 20 float32 = 800 B
    rpath = _write_reference(tmp_path / "eul_mean.nc", (3.0, 7.0, 0.4), (3.0, 6.2, 0.4),
                             n_layers=2)                       # 2 x 2 x 8 x 10 int32 = 1280 B

    stats_doc = {
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 0.4], "lat": [3.0, 6.2, 0.4]}},
            "fg": {"lonlat": {"lon": [3.0, 8.0, 0.25], "lat": [3.0, 5.5, 0.25]}},
        },
        "depth_bins": {"z": [0.0, 50.0, 100.0]},
        "fields": {"ssh_mean": {"grid": "fg", "file": str(fpath), "var": "f"}},
        "references": {"eul_mean": {"grid": "g", "depth_bins": "z", "file": str(rpath),
                                    "u": "u_ref", "v": "v_ref"}},
        "variables": ["thetao", "so"],
        "quantities": {
            "thetao": {"quantum": 0.01, "max": 40.0},
            "so": {"quantum": 0.01, "max": 45.0},
        },
        "items": [
            {
                "name": "fronts", "type": "field_events", "field": "ssh_mean",
                "levels": _seventeen_levels(),
                "holds": _six_holds(),
                "by": ["hold", "level", "direction"],
                "log": True,
                "log_properties": ["thetao", "so"],
                "pending_capacity": 1.0,
            },
            {
                "name": "fronts_stream", "type": "field_events", "field": "ssh_mean",
                "levels": _seventeen_levels(),
                "stream": True,
            },
            {
                "name": "vel", "type": "sums", "grid": "g", "by": ["cell"],
                "quantities": ["u", "thetao"], "products": [["u", "thetao"]],
            },
            {
                "name": "sec", "type": "crossings", "by": ["line", "direction"],
                "log": True, "log_properties": ["thetao", "so"],
                "lines": {"inline": [{"name": "m5", "coords": [[5.0, 4.0], [5.0, 6.0]]}]},
            },
            {
                "name": "h40", "type": "horizon_crossings", "depth": 40.0,
                "by": ["direction"], "log": True, "log_properties": ["thetao", "so"],
            },
        ],
    }
    doc = {
        "mode": {"Fdrift2D": False, "Fdrift3D": True, "time_dir": 1,
                 "var_u": "unod", "var_v": "vnod", "var_w": "w"},
        "mesh": {"type": "fesom2", "meshpath": str(mesh_path)},
        "data": {"ncinput": str(nc), "inicloud": str(seeds),
                 "output_path": str(tmp_path / "out.zarr"),
                 "time_averaging": "instant"},
        "numerics": {"dt": 3600.0, "integrator": "euler", "temporal_interp": True,
                     "uv_interp": "barycentric", "w_interp": "barycentric"},
        "time": {"start_time_idx": 0, "n_steps": 4},
        "statistics": stats_doc,
    }
    yml = tmp_path / "cfg.yaml"
    yml.write_text(yaml.safe_dump(doc, sort_keys=False))
    return yml, load_config(str(yml))


def test_kelp_info_lines(tmp_path, capsys):
    """``info_lines`` and ``kelp info`` print per-input shapes and bytes,
    ``sums`` bins/arrays/quanta, ``field_events`` 39 distinct values and
    per-particle state bytes, ``log_properties`` suffixes, and ``variables``."""
    from kelp.cli.main import main
    from kelp.statistics.config import format_bytes, info_lines

    yml, cfg = _full_info_yaml(tmp_path)
    lines = info_lines(cfg, None)

    # Per-input lines
    assert "    input fields.ssh_mean: 1 x 10 x 20 float32, 800 B" in lines, lines
    assert (f"    input references.eul_mean: 2 x 2 x 8 x 10 int32, "
            f"{format_bytes(1280)} (1280 B)") in lines, lines

    # sums line: 80 bins (8 x 10), 7 arrays (n, invalid, beyond, sum_u, sum_thetao,
    # sum_u__thetao, outside), quanta u 0.001, thetao 0.01
    (vel_line,) = [ln for ln in lines if ln.lstrip().startswith("item vel ")]
    want_vel_bytes = (6 * 80 + 1) * 8
    assert vel_line == (
        f"    item vel (sums, by [cell]): 80 bins, 7 arrays, "
        f"{format_bytes(want_vel_bytes)} ({want_vel_bytes} B); "
        "quanta u 0.001, thetao 0.01"
    ), vel_line

    # field_events with holds: 1 field x 17 levels, 6 holds, 39 distinct values,
    # 204 bins (6 * 17 * 2), state 97 B per particle, rows 75 B + 8 per property,
    # row properties thetao, so (+16 B per row)
    (fe_line,) = [ln for ln in lines if ln.lstrip().startswith("item fronts ")]
    # count (204), failed (204), unresolved (204*3=612), from_start (204), 4 scalar outsides (4)
    want_fe_bytes = (204 + 204 + 612 + 204 + 4) * 8
    assert fe_line.startswith(
        f"    item fronts (field_events, by [hold, level, direction]): "
        f"1 field x 17 levels, 6 holds, 39 distinct values, "
        f"204 bins ({format_bytes(want_fe_bytes)}), "
        f"state 97 B per particle (needs the particle count), "
        f"rows 75 B + 8 per property"
    ), fe_line
    assert "pending_capacity 1" in fe_line, fe_line
    assert fe_line.endswith("; row properties thetao, so (+16 B per row)"), fe_line

    # Stream-only field_events: 0 holds, 17 distinct values, 0 bins (0 B)
    (st_line,) = [ln for ln in lines if ln.lstrip().startswith("item fronts_stream ")]
    assert (
        "1 field x 17 levels, 0 holds, 17 distinct values, 0 bins (0 B), "
        "state 0 B per particle (needs the particle count), rows 75 B + 8 per property"
    ) in st_line, st_line

    # crossings and horizon_crossings with log_properties
    (sec_line,) = [ln for ln in lines if ln.lstrip().startswith("item sec ")]
    assert sec_line.endswith("; row properties thetao, so (+16 B per row)"), sec_line
    (h40_line,) = [ln for ln in lines if ln.lstrip().startswith("item h40 ")]
    assert "; rows 53 B per row; row properties thetao, so (+16 B per row)" in h40_line, h40_line

    # variables line
    assert "    variables: thetao, so (resident snapshots: known at run start)" in lines, lines

    # End-to-end through CLI ``kelp info``
    capsys.readouterr()
    rc = main(["info", str(yml)])
    out = capsys.readouterr().out
    assert rc == 0
    for want in (
        "input fields.ssh_mean: 1 x 10 x 20 float32, 800 B",
        "1 field x 17 levels, 6 holds, 39 distinct values",
        "80 bins, 7 arrays",
        "quanta u 0.001, thetao 0.01",
        "row properties thetao, so (+16 B per row)",
        "variables: thetao, so (resident snapshots: known at run start)",
    ):
        assert want in out, (want, out)


def test_kelp_info_does_not_import_the_run(tmp_path):
    """``kelp info`` imports neither ``kelp.tracking``, ``kelp.statistics.sampler``,
    nor ``kelp.numerics.sampling``."""
    yml, _ = _full_info_yaml(tmp_path)
    code = (
        "import sys\n"
        "from kelp.cli.main import main\n"
        f"rc = main(['info', {str(yml)!r}])\n"
        "assert rc == 0, f'rc={rc}'\n"
        "print([m for m in ('kelp.tracking', 'kelp.statistics.sampler', "
        "'kelp.numerics.sampling') if m in sys.modules])\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert proc.stdout.strip().endswith("[]"), proc.stdout
