"""Memory estimate, run summary lines, and ``kelp info`` for per-particle tables,
the end record, hash classes, positions at ages, the seed lattice and trajectory
sampling.

Verifies:
- A format-1 configuration keeps its exact memory estimate list and summary lines
  (including explicit zero ``set_state_bytes`` and ``class_bytes``).
- Per-particle state for ``along_path``, the end record (38 B with failure
  reasons, 37 B without) and ``snapshots`` with ``per_particle`` (25 B in 3-D,
  17 B in 2-D, per particle and age) is counted in ``particle state`` and
  ``checkpoint copies``; the release columns add nothing.
- Hash classes add ``1 * P`` bytes to ``particle state`` only (never to
  ``checkpoint copies``).
- ``kelp info`` and ``summary_lines`` format table-only items (``primary_array
  is None``) without raising ``KeyError('count')``, report unknown file-backed
  exposure label counts without substituting one region, and print the positions
  table suffix, end record, classes, seed lattice and ``trajectories=sample``.
- ``statistics.max_memory_gb`` refuses oversized tables before any output and
  names the tables in the message.
- ``kelp info`` imports neither ``kelp.tracking``, ``kelp.statistics.sampler``,
  ``kelp.numerics.sampling`` nor ``kelp.statistics.analysis``.
"""
from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pytest
import xarray as xr
import yaml

from tests import _stats_synth as synth


def _write_field(path: Path, lon_edges=(3.0, 7.0, 0.5), lat_edges=(3.0, 7.0, 0.5),
                 *, dtype=np.float32) -> Path:
    lon0, lon1, dlon = lon_edges
    lat0, lat1, dlat = lat_edges
    nlon = int(round((lon1 - lon0) / dlon))
    nlat = int(round((lat1 - lat0) / dlat))
    lon_c = lon0 + (np.arange(nlon) + 0.5) * dlon
    lat_c = lat0 + (np.arange(nlat) + 0.5) * dlat
    da = xr.DataArray(np.zeros((nlat, nlon), dtype=dtype), dims=("lat", "lon"),
                      coords={"lat": lat_c, "lon": lon_c})
    xr.Dataset({"f": da}).to_netcdf(path)
    return path


def _write_label_file(path: Path, *, nx: int = 4, ny: int = 4,
                      n_labels: Optional[int] = None) -> Path:
    lon_e = np.linspace(3.0, 7.0, nx + 1)
    lat_e = np.linspace(3.0, 7.0, ny + 1)
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    if n_labels is None:
        data = np.arange(nx * ny, dtype=np.int32).reshape(ny, nx)
    else:
        data = (np.arange(nx * ny, dtype=np.int32) % int(n_labels)).reshape(ny, nx)
    xr.Dataset(
        {"reg": (("lat", "lon"), data)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(path)
    return path


def _make_state(n: int, *, three_d: bool, track_reason: bool):
    from kelp.core.particles import ParticleState, ParticleStatus

    z = np.full(n, 10.0) if three_d else np.zeros(n)
    reason = np.zeros(n, dtype=np.int8) if track_reason else None
    return ParticleState(
        lon=np.full(n, 5.0), lat=np.full(n, 5.0), z=z,
        status=np.full(n, int(ParticleStatus.ALIVE), dtype=np.int32),
        nearest_node=np.zeros(n, dtype=np.int32),
        u=np.zeros(n), v=np.zeros(n), w=np.zeros(n),
        failure_reason=reason,
    )


def _preflight_set(section: dict, case, tmp_path: Path, *, n_particles: int,
                   n_steps: int = 4, track_reason: bool = True,
                   output_path: Optional[str] = None):
    from kelp.core.config import NumericsConfig

    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = _make_state(n_particles, three_d=bool(case.mode.Fdrift3D),
                       track_reason=track_reason)
    st = synth.stats_for(section, case, tmp_path, n_particles=n_particles,
                         planned_steps=n_steps, numerics=num,
                         output_path=output_path)
    st.preflight(state=init, mesh=case.mesh, mode=case.mode, numerics=num, ds=case.ds,
                 sim_time_start=None, start_time_idx=0, file_times=case.file_times,
                 n_time_total=len(case.file_times), on_exhausted="stop",
                 temporal_interp=True, dt=3600.0, direction=1, start_step_i=0,
                 n_steps=n_steps, particle_offset=0, realization_id=0)
    return st


def _build_yaml_config(tmp_path: Path, *, three_d: bool, statistics: dict,
                       n_seeds: int = 24, n_steps: Optional[int] = 4,
                       track_reason: bool = True) -> Tuple[Path, object]:
    """Write a synthetic 2-D or 3-D FESOM2 YAML config and load it."""
    from kelp.core.config import load_config
    from tests._fesom2_synth import write_meshdiag

    tmp_path.mkdir(parents=True, exist_ok=True)
    nx = synth.GRID_AXIS.size
    gx, gy = np.meshgrid(synth.GRID_AXIS, synth.GRID_AXIS)
    tri = synth._grid_triangles(nx, nx)
    n_nodes = nx * nx
    mesh_path = write_meshdiag(tmp_path / "fesom.mesh.diag.nc", "ugrid",
                               geometry=(gx.ravel(), gy.ravel(), tri + 1))

    n_time = 6
    times = np.arange(n_time, dtype=np.float64) * 3600.0
    t_attrs = {"units": "seconds since 2020-01-01 00:00:00",
               "calendar": "proleptic_gregorian"}
    nc = tmp_path / ("vel3d.nc" if three_d else "vel2d.nc")
    if three_d:
        with xr.open_dataset(mesh_path) as mds:
            n_lev = int(mds.sizes["nz"])
        xr.Dataset(
            {
                "unod": (("time", "nz1", "nod2"), np.zeros((n_time, n_lev - 1, n_nodes))),
                "vnod": (("time", "nz1", "nod2"), np.zeros((n_time, n_lev - 1, n_nodes))),
                "w": (("time", "nz", "nod2"), np.zeros((n_time, n_lev, n_nodes))),
                "ssh": (("time", "nod2"), np.zeros((n_time, n_nodes))),
                "thetao": (("time", "nz1", "nod2"), np.zeros((n_time, n_lev - 1, n_nodes))),
            },
            coords={"time": ("time", times, t_attrs)},
        ).to_netcdf(nc)
        mode_doc = {
            "Fdrift2D": False, "Fdrift3D": True, "time_dir": 1,
            "var_u": "unod", "var_v": "vnod", "var_w": "w",
            "track_failure_reason": bool(track_reason),
        }
        num_doc = {
            "dt": 3600.0, "integrator": "euler", "temporal_interp": True,
            "uv_interp": "barycentric", "w_interp": "barycentric",
        }
        z_val = 10.0
    else:
        xr.Dataset(
            {
                "unod": (("time", "nod2"), np.zeros((n_time, n_nodes))),
                "vnod": (("time", "nod2"), np.zeros((n_time, n_nodes))),
                "ssh": (("time", "nod2"), np.zeros((n_time, n_nodes))),
            },
            coords={"time": ("time", times, t_attrs)},
        ).to_netcdf(nc)
        mode_doc = {
            "Fdrift2D": True, "Fdrift3D": False, "time_dir": 1,
            "var_u": "unod", "var_v": "vnod",
            "track_failure_reason": bool(track_reason),
        }
        num_doc = {
            "dt": 3600.0, "integrator": "euler", "temporal_interp": True,
            "uv_interp": "barycentric",
        }
        z_val = 0.0

    seeds = tmp_path / "seeds.dat"
    rows = [f"{4.5 + 0.01 * (i % 10):.3f} {4.5 + 0.01 * (i // 10):.3f} {z_val:.1f}"
            for i in range(n_seeds)]
    seeds.write_text("\n".join(rows) + "\n")

    time_doc = {"start_time_idx": 0}
    if n_steps is not None:
        time_doc["n_steps"] = int(n_steps)
    doc = {
        "mode": mode_doc,
        "mesh": {"type": "fesom2", "meshpath": str(mesh_path)},
        "data": {"ncinput": str(nc), "inicloud": str(seeds),
                 "output_path": str(tmp_path / "out.zarr"),
                 "time_averaging": "instant"},
        "numerics": num_doc,
        "time": time_doc,
        "statistics": statistics,
    }
    yml = tmp_path / "cfg.yaml"
    yml.write_text(yaml.safe_dump(doc, sort_keys=False))
    return yml, load_config(str(yml))


# ---------------------------------------------------------------------------
# Format-1 estimate and summary are unchanged
# ---------------------------------------------------------------------------

def test_format1_estimate_and_summary_unchanged(tmp_path):
    """The literal ``memory_estimate`` list (with explicit zero
    ``set_state_bytes`` and ``class_bytes``) and ``summary_lines`` for the
    golden format-1 section stay unchanged."""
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

    direct = memory_estimate(
        parsed, n_particles=init.n_particles, shapes=stats.plan.shapes,
        n_generations=1, inputs_bytes=int(stats.inputs.nbytes),
        state_bytes={n: int(it.state_bytes_for(init.n_particles, three_d=True))
                     for n, it in stats._items.items()},
        row_bytes={"sections": 65}, rotated=False,
        scratch_bytes={n: 0 for n in stats._items},
        sampler_bytes=0, variable_bytes=0,
        set_state_bytes=0, class_bytes=0,
    )
    assert direct == expected

    got_summary = "\n".join(stats.summary_lines()).replace(str(store), "<store>") + "\n"
    assert got_summary == (gen.DATA / "summary.txt").read_text()


# ---------------------------------------------------------------------------
# Per-particle table and end-record bytes (3-D and 2-D)
# ---------------------------------------------------------------------------

def test_table_and_record_bytes(tmp_path):
    """P = 1000 in 3-D: ``along_path`` (path, 2 extrema, 3x2 exposure, contact),
    end record (38 B with reasons, 37 B without), and 4-age ``snapshots`` with
    ``per_particle`` add their exact bytes to ``particle state`` and
    ``checkpoint copies`` (no term for the release columns)."""
    from kelp.statistics.config import format_bytes, memory_estimate

    p = 1000
    ages = [1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0, 4.0 / 24.0]
    case = synth.case_3d(n_time=6, scalars=True)

    grids = {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}}
    labels = {
        "reg": {
            "grid": "g",
            "boxes": {
                "a": [3.0, 4.5, 3.0, 7.0],
                "b": [4.5, 5.5, 3.0, 7.0],
                "c": [5.5, 7.0, 3.0, 7.0],
            },
        },
    }
    base_sec = {
        "grids": grids,
        "labels": labels,
        "items": [
            {"name": "sn", "type": "snapshots", "grid": "g", "by": ["cell"],
             "ages_days": ages},
        ],
    }
    full_sec = {
        "grids": grids,
        "labels": labels,
        "variables": ["thetao"],
        "end_record": True,
        "items": [
            {"name": "sn", "type": "snapshots", "grid": "g", "by": ["cell"],
             "ages_days": ages, "per_particle": True},
            {
                "name": "ap", "type": "along_path",
                "path_length": True,
                "extrema": ["z", "thetao"],
                "exposure": {"labels": "reg", "decay_per_day": [0.0, 0.1]},
                "surface_contact": {"depth": 50.0},
            },
        ],
    }

    st_base = _preflight_set(base_sec, case, tmp_path / "base", n_particles=p,
                             track_reason=True)
    st_full = _preflight_set(full_sec, case, tmp_path / "full", n_particles=p,
                             track_reason=True)
    mem_base = dict(st_base.memory)
    mem_full = dict(st_full.memory)

    want_delta = p * ((16 + 64 + 48 + 28) + 38 + 4 * 25)        # no term for release columns
    assert mem_full["particle state"] - mem_base["particle state"] == want_delta
    assert mem_full["checkpoint copies"] - mem_base["checkpoint copies"] == want_delta

    # Direct memory_estimate with set_state_bytes adds to both particle state and checkpoint copies
    direct_zero = dict(memory_estimate(
        st_base.cfg, n_particles=p, shapes=st_base.plan.shapes, n_generations=1,
        inputs_bytes=int(st_base.inputs.nbytes), set_state_bytes=0, class_bytes=0,
    ))
    direct_set = dict(memory_estimate(
        st_base.cfg, n_particles=p, shapes=st_base.plan.shapes, n_generations=1,
        inputs_bytes=int(st_base.inputs.nbytes), set_state_bytes=38 * p, class_bytes=0,
    ))
    assert direct_set["particle state"] - direct_zero["particle state"] == 38 * p
    assert direct_set["checkpoint copies"] - direct_zero["checkpoint copies"] == 38 * p

    # Without failure reasons, end record is 37 B per particle
    st_noreason = _preflight_set(full_sec, case, tmp_path / "noreason", n_particles=p,
                                 track_reason=False)
    mem_nr = dict(st_noreason.memory)
    want_delta_nr = p * ((16 + 64 + 48 + 28) + 37 + 4 * 25)
    assert mem_nr["particle state"] - mem_base["particle state"] == want_delta_nr
    assert mem_nr["checkpoint copies"] - mem_base["checkpoint copies"] == want_delta_nr

    # Summary lines: table-only along_path, positions table suffix, end record
    slines = st_full.summary_lines()
    assert f"    ap (along_path): table, 156 B per particle ({format_bytes(156 * p)})" in slines, slines
    (sn_line,) = [ln for ln in slines if ln.lstrip().startswith("sn (snapshots,")]
    assert sn_line.endswith("; positions table 25 B per particle and age"), sn_line
    assert "    end record: 38 B per particle" in slines, slines

    slines_nr = st_noreason.summary_lines()
    assert "    end record: 37 B per particle" in slines_nr, slines_nr


def test_2d_run_counts_the_2d_bytes(tmp_path):
    """In a 2-D run, ``along_path`` (path_length + one field extremum) and
    4-age ``snapshots`` with ``per_particle`` count ``8 + 32`` and ``4 * 17`` B
    per particle in the run's plan, in ``summary_lines`` and in ``kelp info``."""
    from kelp.statistics.config import format_bytes, info_lines

    p = 1000
    ages = [1.0 / 24.0, 2.0 / 24.0, 3.0 / 24.0, 4.0 / 24.0]
    fpath = _write_field(tmp_path / "f2d.nc")
    case = synth.case_2d(n_time=6)

    grids = {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}}
    fields = {"eta": {"grid": "g", "file": str(fpath), "var": "f"}}
    base_sec = {
        "grids": grids,
        "fields": fields,
        "items": [
            {"name": "sn", "type": "snapshots", "grid": "g", "by": ["cell"],
             "ages_days": ages},
        ],
    }
    sec_2d = {
        "grids": grids,
        "fields": fields,
        "items": [
            {"name": "sn", "type": "snapshots", "grid": "g", "by": ["cell"],
             "ages_days": ages, "per_particle": True},
            {"name": "ap", "type": "along_path", "path_length": True, "extrema": ["eta"]},
        ],
    }

    st_base = _preflight_set(base_sec, case, tmp_path / "base", n_particles=p)
    st_2d = _preflight_set(sec_2d, case, tmp_path / "run2d", n_particles=p)
    mem_base = dict(st_base.memory)
    mem_2d = dict(st_2d.memory)

    want_delta = p * ((8 + 32) + 4 * 17)
    assert mem_2d["particle state"] - mem_base["particle state"] == want_delta
    assert mem_2d["checkpoint copies"] - mem_base["checkpoint copies"] == want_delta

    slines = st_2d.summary_lines()
    assert f"    ap (along_path): table, 40 B per particle ({format_bytes(40 * p)})" in slines, slines
    (sn_sum,) = [ln for ln in slines if ln.lstrip().startswith("sn (snapshots,")]
    assert sn_sum.endswith("; positions table 17 B per particle and age"), sn_sum

    _yml, cfg_2d = _build_yaml_config(tmp_path / "info2d", three_d=False, statistics=sec_2d)
    ilines = info_lines(cfg_2d, None)
    assert "    item ap (along_path): table, 40 B per particle (needs the particle count)" in ilines, ilines
    (sn_info,) = [ln for ln in ilines if ln.lstrip().startswith("item sn (snapshots,")]
    assert sn_info.endswith("; positions table 17 B per particle and age"), sn_info


# ---------------------------------------------------------------------------
# kelp info: exposure on a file-backed label
# ---------------------------------------------------------------------------

def test_kelp_info_exposure_on_a_label_file(tmp_path, capsys):
    """When ``along_path.exposure`` uses a file-backed label definition,
    ``kelp info`` never computes exposure bytes with one region: it gives the
    known per-particle bytes and ``+ 8 B per region and decay (needs the label
    values)``."""
    from kelp.cli.main import main
    from kelp.statistics.config import info_lines

    lpath = _write_label_file(tmp_path / "reg.nc", nx=4, ny=4, n_labels=5)
    sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"file_reg": {"grid": "g", "file": str(lpath), "var": "reg"}},
        "items": [
            {
                "name": "exp_only", "type": "along_path",
                "exposure": {"labels": "file_reg", "decay_per_day": [0.0, 0.1]},
            },
            {
                "name": "exp_plus", "type": "along_path",
                "path_length": True,
                "extrema": ["z"],
                "exposure": {"labels": "file_reg", "decay_per_day": [0.0, 0.1]},
            },
        ],
    }
    yml, cfg = _build_yaml_config(tmp_path / "info_file_lab", three_d=True, statistics=sec)
    lines = info_lines(cfg, None)

    (only_line,) = [ln for ln in lines if "exp_only (along_path)" in ln]
    assert only_line == (
        "    item exp_only (along_path): table, 0 B per particle "
        "+ 8 B per region and decay (needs the label values)"
    ), only_line
    assert "16 B" not in only_line
    assert "needs the particle count" not in only_line

    (plus_line,) = [ln for ln in lines if "exp_plus (along_path)" in ln]
    assert plus_line == (
        "    item exp_plus (along_path): table, 48 B per particle "
        "+ 8 B per region and decay (needs the label values)"
    ), plus_line
    assert "64 B" not in plus_line
    assert "needs the particle count" not in plus_line

    capsys.readouterr()
    rc = main(["info", str(yml)])
    out = capsys.readouterr().out
    assert rc == 0
    assert only_line in out
    assert plus_line in out


# ---------------------------------------------------------------------------
# Hash classes counted once in particle state, never in checkpoint copies
# ---------------------------------------------------------------------------

def test_classes_are_counted_once(tmp_path):
    """``statistics.classes`` adds ``1 * P`` bytes to ``particle state`` and
    nothing to ``checkpoint copies`` (recomputed on every leg)."""
    from kelp.statistics.config import memory_estimate

    p = 1000
    case = synth.case_2d(n_time=4)
    base_sec = {
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "n", "type": "counts", "grid": "g", "by": ["cell"]}],
    }
    cls_sec = dict(base_sec, classes={"count": 8, "seed": 20261203})

    st_no = _preflight_set(base_sec, case, tmp_path / "no_cls", n_particles=p)
    st_cls = _preflight_set(cls_sec, case, tmp_path / "with_cls", n_particles=p)
    mem_no = dict(st_no.memory)
    mem_cls = dict(st_cls.memory)

    assert mem_cls["particle state"] - mem_no["particle state"] == p
    assert mem_cls["checkpoint copies"] == mem_no["checkpoint copies"]
    assert mem_cls["total"] - mem_no["total"] == p

    # Direct memory_estimate with explicit class_bytes and with default on stats.classes
    d_no = dict(memory_estimate(
        st_no.cfg, n_particles=p, shapes=st_no.plan.shapes, n_generations=1,
        inputs_bytes=int(st_no.inputs.nbytes),
    ))
    d_explicit = dict(memory_estimate(
        st_no.cfg, n_particles=p, shapes=st_no.plan.shapes, n_generations=1,
        inputs_bytes=int(st_no.inputs.nbytes), class_bytes=p,
    ))
    d_default = dict(memory_estimate(
        st_cls.cfg, n_particles=p, shapes=st_cls.plan.shapes, n_generations=1,
        inputs_bytes=int(st_cls.inputs.nbytes),
    ))
    assert d_explicit["particle state"] - d_no["particle state"] == p
    assert d_explicit["checkpoint copies"] == d_no["checkpoint copies"]
    assert d_default["particle state"] - d_no["particle state"] == p
    assert d_default["checkpoint copies"] == d_no["checkpoint copies"]

    assert "    classes: 8 (seed 20261203)" in st_cls.summary_lines()
    assert not any("classes:" in ln for ln in st_no.summary_lines())


# ---------------------------------------------------------------------------
# kelp info and summary lines for all new terms
# ---------------------------------------------------------------------------

def test_kelp_info_lines(tmp_path, capsys):
    """``info_lines``, CLI ``kelp info`` and ``summary_lines`` print the
    table-only ``along_path`` line (even alongside an item whose axes are
    unknown, without ``KeyError('count')``), the ``snapshots`` positions table
    suffix, ``end record``, ``classes``, ``seed lattice`` per pulse and
    ``trajectories=sample``."""
    from kelp.cli.main import main
    from kelp.statistics.config import format_bytes, info_lines

    sec = {
        "trajectories": {"sample": 0.25, "seed": 42},
        "classes": {"count": 8, "seed": 20261203},
        "end_record": True,
        "seed_grid": {"shape": [2, 3, 4]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {
            "reg": {
                "grid": "g",
                "boxes": {
                    "a": [3.0, 4.5, 3.0, 7.0],
                    "b": [4.5, 5.5, 3.0, 7.0],
                    "c": [5.5, 7.0, 3.0, 7.0],
                },
            },
        },
        "windows": {"daily": {"every_days": 1.0}},
        "variables": ["thetao"],
        "items": [
            {"name": "win_cnt", "type": "counts", "grid": "g", "window": "daily",
             "by": ["cell", "window"]},
            {
                "name": "ap", "type": "along_path",
                "path_length": True,
                "extrema": ["z", "thetao"],
                "exposure": {"labels": "reg", "decay_per_day": [0.0, 0.1]},
                "surface_contact": {"depth": 50.0},
            },
            {
                "name": "sn", "type": "snapshots", "grid": "g", "by": ["cell", "class"],
                "ages_days": [1.0 / 24.0, 2.0 / 24.0],
                "per_particle": True,
            },
        ],
    }

    # Even with n_steps=None (so win_cnt has unknown bins), along_path is built and formatted
    yml_nosteps, cfg_nosteps = _build_yaml_config(
        tmp_path / "nosteps", three_d=True, statistics=sec, n_seeds=24, n_steps=None,
        track_reason=True,
    )
    lines = info_lines(cfg_nosteps, None)
    assert "trajectories=sample" in lines[0], lines[0]
    (win_line,) = [ln for ln in lines if ln.lstrip().startswith("item win_cnt ")]
    assert "bins: known at run start" in win_line, win_line
    assert (
        "    item ap (along_path): table, 156 B per particle (needs the particle count)"
    ) in lines, lines
    (sn_line,) = [ln for ln in lines if ln.lstrip().startswith("item sn ")]
    assert sn_line.endswith("; positions table 25 B per particle and age"), sn_line
    assert "    end record: 38 B per particle" in lines, lines
    assert "    classes: 8 (seed 20261203)" in lines, lines
    assert "    seed lattice: 2 x 3 x 4 per pulse" in lines, lines

    # Without failure reasons: 37 B per particle
    cfg_nr = copy.deepcopy(cfg_nosteps)
    cfg_nr.mode.track_failure_reason = False
    lines_nr = info_lines(cfg_nr, None)
    assert "    end record: 37 B per particle" in lines_nr, lines_nr

    # CLI kelp info end-to-end
    capsys.readouterr()
    rc = main(["info", str(yml_nosteps)])
    out = capsys.readouterr().out
    assert rc == 0
    for want in (
        "trajectories=sample",
        "    item ap (along_path): table, 156 B per particle (needs the particle count)",
        "; positions table 25 B per particle and age",
        "    end record: 38 B per particle",
        "    classes: 8 (seed 20261203)",
        "    seed lattice: 2 x 3 x 4 per pulse",
    ):
        assert want in out, (want, out)

    # Run summary_lines carries every corresponding line
    case = synth.case_3d(n_time=6, scalars=True)
    st = _preflight_set(sec, case, tmp_path / "run_sum", n_particles=24, n_steps=4,
                        track_reason=True)
    slines = st.summary_lines()
    assert "trajectories=sample" in slines[0], slines[0]
    assert f"    ap (along_path): table, 156 B per particle ({format_bytes(156 * 24)})" in slines, slines
    (sn_sum,) = [ln for ln in slines if ln.lstrip().startswith("sn (snapshots,")]
    assert sn_sum.endswith("; positions table 25 B per particle and age"), sn_sum
    assert "    end record: 38 B per particle" in slines, slines
    assert "    classes: 8 (seed 20261203)" in slines, slines
    assert "    seed lattice: 2 x 3 x 4 per pulse" in slines, slines


# ---------------------------------------------------------------------------
# Cap refusal names the tables and happens before any output
# ---------------------------------------------------------------------------

def test_cap_refusal_names_the_tables(tmp_path):
    """``statistics.max_memory_gb`` too small for an ``along_path`` exposure
    table of 1000 regions is refused before any trajectory or statistics
    output is written, naming the table item and the end record."""
    from kelp.tracking import run_tracking

    lpath = _write_label_file(tmp_path / "many1000.nc", nx=40, ny=25, n_labels=1000)
    sec = {
        "max_memory_gb": 1.0 / 1024.0,          # 1 MiB; 1000 P x 1000 regions x 8 B = 8 MB per copy
        "end_record": True,
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.1], "lat": [3.0, 7.0, 0.16]}}},
        "labels": {"many": {"grid": "g", "file": str(lpath), "var": "reg"}},
        "items": [{
            "name": "exp_tbl", "type": "along_path",
            "exposure": {"labels": "many", "decay_per_day": [0.0]},
        }],
    }
    run_dir = tmp_path / "refused_run"
    _yml, cfg = _build_yaml_config(run_dir, three_d=False, statistics=sec,
                                   n_seeds=1000, n_steps=2, track_reason=True)
    with pytest.raises(ValueError) as exc_info:
        run_tracking(cfg, verbose=False)
    msg = str(exc_info.value)
    assert msg.startswith("statistics.max_memory_gb:"), msg
    assert "exp_tbl 8000000 B" in msg, msg
    assert "end record 38000 B" in msg, msg
    assert not Path(cfg.data.output_path).exists()
    assert not (run_dir / "out_stats.zarr").exists()


# ---------------------------------------------------------------------------
# Import isolation of kelp info
# ---------------------------------------------------------------------------

def test_kelp_info_does_not_import_the_run(tmp_path):
    """``kelp info`` on a configuration with tables, end record, classes, seed
    lattice and sampled trajectories imports neither ``kelp.tracking``,
    ``kelp.statistics.sampler``, ``kelp.numerics.sampling`` nor
    ``kelp.statistics.analysis``."""
    sec = {
        "trajectories": {"sample": 0.25, "seed": 42},
        "classes": {"count": 8, "seed": 20261203},
        "end_record": True,
        "seed_grid": {"shape": [2, 3, 4]},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {
            "reg": {"grid": "g", "boxes": {"a": [3.0, 5.0, 3.0, 7.0],
                                           "b": [5.0, 7.0, 3.0, 7.0]}},
        },
        "variables": ["thetao"],
        "items": [
            {
                "name": "ap", "type": "along_path",
                "path_length": True,
                "extrema": ["z", "thetao"],
                "exposure": {"labels": "reg", "decay_per_day": [0.0, 0.1]},
                "surface_contact": {"depth": 50.0},
            },
            {
                "name": "sn", "type": "snapshots", "grid": "g", "by": ["cell", "class"],
                "ages_days": [1.0 / 24.0, 2.0 / 24.0],
                "per_particle": True,
            },
        ],
    }
    yml, _ = _build_yaml_config(tmp_path / "iso", three_d=True, statistics=sec, n_seeds=24)
    code = (
        "import sys\n"
        "from kelp.cli.main import main\n"
        f"rc = main(['info', {str(yml)!r}])\n"
        "assert rc == 0, f'rc={rc}'\n"
        "bad = [m for m in ('kelp.tracking', 'kelp.statistics.sampler', "
        "'kelp.numerics.sampling', 'kelp.statistics.analysis') if m in sys.modules]\n"
        "print(bad)\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
    )
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert proc.stdout.strip().endswith("[]"), proc.stdout
