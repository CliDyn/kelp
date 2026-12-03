"""In-run statistics: ``sums`` (fixed-point sums, products and decoding).

Tests cover: exact fixed-point sums and products on constant fields, exact age
accumulation, matched validity (a NaN quantity removes a sample from every sum),
integer-difference eddy velocities against a reference, invalid references
(outside grid, outside depth layers, fill cell), ``beyond_max: refuse`` and
``count``, validity precedence between non-finite and beyond-max samples
(including infinite velocities under ``refuse``), two-layer label items
(unweighted and weighted) with outside-before-validity ordering, eddy-only items
not applying the bound of ``u``, overflow-safe eddy samples beyond int64,
``every_steps`` and ``min_follow_up_days``, backward runs with flow-sense
velocities and positive age, weighted integer sums and decoding, decoded
means/moments/covariances, headroom axis bounds and custom-scalar preflight
advice, 3-D requirements for ``w`` and ``z``, agreement with ``counts``, and
item attributes.

All data is synthetic.
"""
from __future__ import annotations

import dataclasses
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import NumericsConfig
from kelp.core.particles import make_state
from kelp.statistics.config import GridSpec
from kelp.statistics.grids import build_grid
from kelp.statistics.read import open_statistics
from kelp.statistics.store import read_generation
from tests import _stats_synth as synth

FILE_DT = synth.FILE_DT
LON = np.array([4.3, 4.7, 5.1, 5.3, 4.9, 5.5])
LAT = np.array([4.3, 4.8, 5.2, 4.95, 5.05, 5.4])

#: Default lon-lat grid covering the 2-D synthetic mesh [3, 7] x [3, 7].
GRID_DEF = {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 2.0]}}


def _numerics(dt: float = FILE_DT, integrator: str = "euler", temporal: bool = True, **kw):
    kw.setdefault("uv_interp", "barycentric")
    kw.setdefault("w_interp", "barycentric")
    kw.setdefault("sample_interp", "barycentric")
    return NumericsConfig(dt=float(dt), integrator=integrator, temporal_interp=temporal, **kw)


def _state(lon, lat, z=None, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    return st.replace(**kw) if kw else st


def _case_2d_const(*, n_time: int = 10, u=0.25, v=-0.1, thetao=3.21, so=None,
                   thetao_units: str | None = "degC", calendar: str | None = None):
    """A 2-D FESOM2 node-velocity case with specified u, v and optional scalars.

    ``u``, ``v``, ``thetao``, ``so`` may be scalars or arrays broadcastable to
    ``(n_time, n_nodes)``.
    """
    case = synth.case_2d(n_time=n_time, calendar=calendar, node_velocity=True)
    nn = case.mesh.n_nodes
    shape = (n_time, nn)
    dvars = {
        "unod": (("time", "nod2"), np.broadcast_to(np.asarray(u, dtype=np.float64), shape).copy()),
        "vnod": (("time", "nod2"), np.broadcast_to(np.asarray(v, dtype=np.float64), shape).copy()),
        "ssh": (("time", "nod2"), np.zeros(shape, dtype=np.float64)),
    }
    if thetao is not None:
        arr = np.broadcast_to(np.asarray(thetao, dtype=np.float64), shape).copy()
        dvars["thetao"] = (("time", "nod2"), arr) if thetao_units is None else (
            ("time", "nod2"), arr, {"units": thetao_units})
    if so is not None:
        arr = np.broadcast_to(np.asarray(so, dtype=np.float64), shape).copy()
        dvars["so"] = (("time", "nod2"), arr)
    ds = xr.Dataset(dvars, coords={"time": case.ds.coords["time"]})
    return dataclasses.replace(case, ds=ds)


def _write_reference(path: Path, lon_spec, lat_spec, u_val, v_val, *,
                     layers: int | None = None) -> str:
    """Write a lon-lat reference NetCDF matching cell centres of ``lon_spec`` / ``lat_spec``."""
    g = build_grid(GridSpec("r", "lonlat", lon=tuple(lon_spec), lat=tuple(lat_spec)))
    lon_c, lat_c = g.lon_centres(), g.lat_centres()
    if layers is None:
        dims = ("lat", "lon")
        shape = (g.nlat, g.nlon)
        coords = {"lat": lat_c, "lon": lon_c}
    else:
        dims = ("layer", "lat", "lon")
        shape = (int(layers), g.nlat, g.nlon)
        coords = {"layer": np.arange(int(layers), dtype=np.int32), "lat": lat_c, "lon": lon_c}
    ds = xr.Dataset(
        {
            "u_ref": (dims, np.broadcast_to(np.asarray(u_val, dtype=np.float64), shape).copy()),
            "v_ref": (dims, np.broadcast_to(np.asarray(v_val, dtype=np.float64), shape).copy()),
        },
        coords=coords,
    )
    ds.to_netcdf(path)
    return str(path)


def _write_labels(path: Path, lon_spec, lat_spec, data: np.ndarray,
                  names=None) -> str:
    """Write a ``(layer, lat, lon)`` label NetCDF matching cell centres."""
    g = build_grid(GridSpec("l", "lonlat", lon=tuple(lon_spec), lat=tuple(lat_spec)))
    lon_c, lat_c = g.lon_centres(), g.lat_centres()
    dvars = {"label": (("layer", "lat", "lon"), np.asarray(data, dtype=np.int32))}
    if names is not None:
        dvars["label_name"] = (("name",), np.asarray(names, dtype=str))
    ds = xr.Dataset(dvars, coords={"lat": lat_c, "lon": lon_c})
    ds.to_netcdf(path)
    return str(path)


def _run_sums(case, init, numerics, section, tmp_path, *, n_steps: int,
              direction: int = 1, particle_offset: int = 0, particle_weights=None):
    """Build a statistics set, preflight and run ``run_single_realization``."""
    from kelp.tracking import run_single_realization

    store = tmp_path / "out_stats.zarr"
    sec = dict(section)
    sec.setdefault("output_path", str(store))
    stats = synth.stats_for(sec, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=n_steps, numerics=numerics,
                            particle_offset=particle_offset,
                            particle_weights=particle_weights)
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start_time_idx = 0 if direction > 0 else n_time - 1
    temporal = bool(numerics.temporal_interp)
    stats.preflight(
        state=init, mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=start_time_idx, file_times=case.file_times,
        n_time_total=n_time, on_exhausted="stop", temporal_interp=temporal,
        dt=float(numerics.dt), direction=int(direction), start_step_i=0,
        n_steps=n_steps, particle_offset=particle_offset, realization_id=0)
    sample_vars = stats.read_vars() or None
    run_single_realization(
        case.mesh, case.ds, case.reader, init, mode, numerics,
        start_time_idx=start_time_idx, n_steps=n_steps, n_time_total=n_time,
        on_exhausted="stop", temporal_interp=temporal, file_times=case.file_times,
        file_dt=case.file_dt, sample_vars=sample_vars,
        particle_offset=particle_offset, stats=stats)
    return store, stats


# ---------------------------------------------------------------------------
# Core sums and fixed-point rules
# ---------------------------------------------------------------------------

def test_constant_fields_give_exact_sums(tmp_path):
    case = _case_2d_const(n_time=10, u=0.25, v=-0.1, thetao=3.21)
    init = _state(LON, LAT)
    section = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u", "v", "thetao"],
            "products": [["u", "u"], ["u", "v"], ["thetao", "thetao"]],
        }],
    }
    store, _stats = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=8)
    ds = open_statistics(str(store)).items["m"]
    assert ds["n"].dtype == np.int64
    assert ds["sum_u"].dtype == np.int64
    assert int(ds["n"].sum()) == 48
    assert int(ds["sum_u"].sum()) == 250 * 48
    assert int(ds["sum_v"].sum()) == -100 * 48
    assert int(ds["sum_u__u"].sum()) == 62500 * 48
    assert int(ds["sum_u__v"].sum()) == -25000 * 48
    assert int(ds["sum_thetao"].sum()) == 321 * 48
    assert int(ds["sum_thetao__thetao"].sum()) == 321 * 321 * 48
    assert int(ds["invalid"].sum()) == 0
    assert int(ds["beyond"].sum()) == 0
    assert int(ds["outside"]) == 0


def test_age_is_exact(tmp_path):
    case = _case_2d_const(n_time=10, u=0.0, v=0.0, thetao=None)
    init = _state([5.0], [5.0])
    section = {
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "a", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["age"],
            "products": [["age", "age"]],
        }],
    }
    store, stats = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=8)
    assert stats.sample_needs == frozenset()
    ds = open_statistics(str(store)).items["a"]
    assert int(ds["n"].sum()) == 8
    assert int(ds["sum_age"].sum()) == sum(range(1, 9))            # 36
    assert int(ds["sum_age__age"].sum()) == sum(k * k for k in range(1, 9))  # 204
    np.testing.assert_allclose(ds["mean_age"].values[ds["n"].values > 0], 4.5, rtol=0, atol=0)


def test_a_nan_quantity_removes_the_sample_from_every_sum(tmp_path):
    case = _case_2d_const(n_time=6, u=0.0, v=0.0, thetao=3.21)
    lon_nodes = np.asarray(case.mesh.nodes_lon)
    thetao = np.where(lon_nodes >= 5.0, np.nan, 3.21)[None, :]
    case = _case_2d_const(n_time=6, u=0.0, v=0.0, thetao=thetao)
    # Two cells in lon: [3, 5) (cell 0, valid) and [5, 7) (cell 1, NaN thetao)
    init = _state([3.7, 4.1, 5.7, 6.1], [4.5, 4.5, 4.5, 4.5])
    section = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 2.0], "lat": [3.0, 7.0, 4.0]}}},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u", "thetao"],
            "products": [["u", "u"], ["u", "thetao"]],
        }],
    }
    # Give u a non-zero value only in the dataset after we move? Better: small u = 0.05 so
    # particles stay well inside their 2-degree cells over 4 hourly steps (~0.006 deg total).
    case = _case_2d_const(n_time=6, u=0.05, v=0.0, thetao=thetao)
    store, _stats = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=4)
    ds = open_statistics(str(store)).items["m"]
    # Cell 0: 2 particles x 4 steps = 8 valid; cell 1: 2 particles x 4 steps = 8 invalid
    assert ds["n"].values.tolist() == [8, 0]
    assert ds["invalid"].values.tolist() == [0, 8]
    assert ds["beyond"].values.tolist() == [0, 0]
    assert ds["sum_u"].values.tolist() == [50 * 8, 0]
    assert ds["sum_thetao"].values.tolist() == [321 * 8, 0]
    assert ds["sum_u__u"].values.tolist() == [2500 * 8, 0]
    assert ds["sum_u__thetao"].values.tolist() == [50 * 321 * 8, 0]
    assert np.isnan(ds["mean_u"].values[1])


# ---------------------------------------------------------------------------
# Eddy velocities and references
# ---------------------------------------------------------------------------

def test_eddy_velocity_is_the_integer_difference(tmp_path):
    # u = 0.2504 -> I(u) = 250; u_ref = 0.2495 -> I(u_ref) = 250 (half to even).
    # I(u) - I(u_ref) = 0, whereas I(u - u_ref) = rint(0.9) = 1 and truncation gives 250 - 249 = 1.
    case = _case_2d_const(n_time=10, u=0.2504, v=-0.1004, thetao=None)
    init = _state(LON, LAT)
    ref_file = _write_reference(tmp_path / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0],
                                0.2495, -0.0995)
    section = {
        "grids": {"g": GRID_DEF},
        "references": {"r": {"grid": "g", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
        "items": [{
            "name": "e", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u", "v", "u_eddy", "v_eddy"],
            "products": [["u_eddy", "u_eddy"], ["v_eddy", "v_eddy"]],
            "reference": "r",
        }],
    }
    store, _stats = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=8)
    ds = open_statistics(str(store)).items["e"]
    assert int(ds["n"].sum()) == 48
    assert int(ds["invalid"].sum()) == 0
    assert int(ds["sum_u_eddy"].sum()) == 0
    assert int(ds["sum_u_eddy__u_eddy"].sum()) == 0
    assert int(ds["sum_v_eddy"].sum()) == 0
    assert int(ds["sum_v_eddy__v_eddy"].sum()) == 0


def test_invalid_reference_makes_the_sample_invalid(tmp_path):
    # (a) outside the reference grid and (b) a fill cell in the reference (2-D)
    case2 = _case_2d_const(n_time=6, u=0.0, v=0.0, thetao=None)
    # Reference grid covers [3, 5] x [3, 7] (1 lon cell x 2 lat cells); upper lat cell is NaN fill
    ref2 = _write_reference(tmp_path / "ref2.nc", [3.0, 5.0, 2.0], [3.0, 7.0, 2.0],
                            np.array([[0.1], [np.nan]]), np.array([[0.0], [0.0]]))
    # pt0 at (4.0, 4.0): valid ref; pt1 at (4.0, 6.0): fill cell; pt2 at (6.0, 4.0): outside ref grid
    init2 = _state([4.0, 4.0, 6.0], [4.0, 6.0, 4.0])
    section2 = {
        "grids": {
            "g": GRID_DEF,
            "rg": {"lonlat": {"lon": [3.0, 5.0, 2.0], "lat": [3.0, 7.0, 2.0]}},
        },
        "references": {"r": {"grid": "rg", "file": ref2, "u": "u_ref", "v": "v_ref"}},
        "items": [{
            "name": "e", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u_eddy"],
            "reference": "r",
        }],
    }
    store2, _ = _run_sums(case2, init2, _numerics(), section2, tmp_path / "case2d", n_steps=3)
    ds2 = open_statistics(str(store2)).items["e"]
    # Grid cells of g (2x2): cell 0=(3-5,3-5), cell 1=(5-7,3-5), cell 2=(3-5,5-7), cell 3=(5-7,5-7)
    assert ds2["n"].values.tolist() == [3, 0, 0, 0]
    assert ds2["invalid"].values.tolist() == [0, 3, 3, 0]
    assert ds2["sum_u_eddy"].values.tolist() == [-100 * 3, 0, 0, 0]

    # (c) outside the reference depth layers (3-D)
    case3 = synth.case_3d(n_time=6)
    # Zero velocities so particles keep their depths
    for vname in ("unod", "vnod", "w"):
        case3.ds[vname] = xr.zeros_like(case3.ds[vname])
    ref3 = _write_reference(tmp_path / "ref3.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0],
                            0.1, 0.0, layers=2)
    # Depth bins [0, 20, 50]: pt0 at z=10 (layer 0, valid); pt1 at z=75 (outside depth_bins -> invalid)
    init3 = _state([4.0, 6.0], [4.0, 4.0], z=[10.0, 75.0])
    section3 = {
        "grids": {"g": GRID_DEF},
        "depth_bins": {"db": [0.0, 20.0, 50.0]},
        "references": {"r": {"grid": "g", "depth_bins": "db", "file": ref3,
                             "u": "u_ref", "v": "v_ref"}},
        "items": [{
            "name": "e", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u_eddy"],
            "reference": "r",
        }],
    }
    store3, _ = _run_sums(case3, init3, _numerics(), section3, tmp_path / "case3d", n_steps=3)
    ds3 = open_statistics(str(store3)).items["e"]
    assert ds3["n"].values.tolist() == [3, 0, 0, 0]
    assert ds3["invalid"].values.tolist() == [0, 3, 0, 0]
    assert ds3["sum_u_eddy"].values.tolist() == [-100 * 3, 0, 0, 0]


# ---------------------------------------------------------------------------
# beyond_max: refuse and count; eddy-only bound; int64 overflow guard
# ---------------------------------------------------------------------------

def _beyond_case():
    # 7 hourly records: u = 0.0 except record 4 where u = 7.5 (end of step 3).
    case = _case_2d_const(n_time=7, u=0.0, v=0.0, thetao=None)
    u = np.zeros_like(case.ds["unod"].values)
    u[4, :] = 7.5
    case.ds["unod"] = (("time", "nod2"), u)
    return case


def test_beyond_max_refuse_stops_at_the_step(tmp_path):
    case = _beyond_case()
    init = _state([5.0], [5.0])
    section = {
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u"],
        }],
    }
    with pytest.raises(ValueError, match=r"statistics item 'm'.*'u'.*7\.5.*step 3.*particle 10"):
        _run_sums(case, init, _numerics(), section, tmp_path / "r1", n_steps=5,
                  particle_offset=10)
    # Refuse stops even when the particle is outside the item's grid
    section_out = dict(section, grids={"g": {"lonlat": {"lon": [0.0, 2.0, 2.0],
                                                        "lat": [0.0, 2.0, 2.0]}}})
    with pytest.raises(ValueError, match=r"statistics item 'm'.*'u'.*7\.5.*step 3"):
        _run_sums(case, init, _numerics(), section_out, tmp_path / "r2", n_steps=5)


def test_beyond_max_count(tmp_path):
    case = _case_2d_const(n_time=7, u=0.25, v=0.0, thetao=None)
    u = np.full_like(case.ds["unod"].values, 0.25)
    u[4, :] = 7.5  # end of step 3; step 4 moves from record 4 (still inside [3, 7] mesh)
    # Keep motion tiny by setting u=0.0 on steps 0..3? Wait: Euler step 4 advects with record 4's
    # u=7.5 m/s * 3600 s = 27 km ~ 0.24 deg, well inside [3, 7] starting from lon=4.5!
    case.ds["unod"] = (("time", "nod2"), u)
    init = _state([4.5], [5.0])
    section = {
        "beyond_max": "count",
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u"],
        }],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=5)
    ds = open_statistics(str(store)).items["m"]
    assert int(ds["beyond"].sum()) == 1
    assert int(ds["n"].sum()) == 4
    assert int(ds["invalid"].sum()) == 0
    assert int(ds["sum_u"].sum()) == 250 * 4


def test_non_finite_and_beyond_max_precedence(tmp_path):
    # A single particle at the end of step 0 has both a finite velocity beyond
    # u.max (7.5 > 6.0) and a non-finite scalar (thetao = NaN).
    case = _case_2d_const(n_time=3, u=0.0, v=0.0, thetao=3.0)
    u = np.zeros_like(case.ds["unod"].values)
    t = np.full_like(case.ds["thetao"].values, 3.0)
    u[1, :] = 7.5
    t[1, :] = np.nan
    case.ds["unod"] = (("time", "nod2"), u)
    case.ds["thetao"] = (("time", "nod2"), t, {"units": "degC"})
    init = _state([5.0], [5.0])
    section = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u", "thetao"],
        }],
    }
    # Under beyond_max: refuse, the finite beyond-max value stops the run even
    # when another listed quantity is non-finite.
    with pytest.raises(ValueError, match=r"statistics item 'm'.*'u'.*7\.5.*step 0"):
        _run_sums(case, init, _numerics(), dict(section, beyond_max="refuse"),
                  tmp_path / "refuse", n_steps=1)

    # Under beyond_max: count, non-finite takes precedence over beyond-max.
    store, _ = _run_sums(case, init, _numerics(), dict(section, beyond_max="count"),
                         tmp_path / "count", n_steps=1)
    ds = open_statistics(str(store)).items["m"]
    assert (int(ds["n"].sum()), int(ds["invalid"].sum()), int(ds["beyond"].sum())) == (0, 1, 0)


def test_infinite_velocity_counts_as_invalid_under_refuse(tmp_path):
    # u = +inf is non-finite, so under beyond_max: refuse it must count as
    # invalid without stopping the run or emitting a RuntimeWarning.
    # Place the particle strictly inside a mesh triangle (mesh nodes lie on
    # multiples of 0.5 deg) so every barycentric weight is positive and the
    # sampled velocity stays +inf rather than becoming 0.0 * inf = NaN.
    case = _case_2d_const(n_time=3, u=0.0, v=0.0, thetao=None)
    u = np.zeros_like(case.ds["unod"].values)
    u[1, :] = np.inf
    case.ds["unod"] = (("time", "nod2"), u)
    init = _state([4.3], [4.4])
    section = {
        "beyond_max": "refuse",
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u"],
        }],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=1)
    ds = open_statistics(str(store)).items["m"]
    assert (int(ds["n"].sum()), int(ds["invalid"].sum()), int(ds["beyond"].sum())) == (0, 1, 0)


def test_label_item_with_two_layers(tmp_path):
    # 2x2 grid: cells (lon, lat):
    #   (0,0): [3,5)x[3,5)   (1,0): [5,7)x[3,5)
    #   (0,1): [3,5)x[5,7)   (1,1): [5,7)x[5,7)
    # Build spatially varying u and thetao on the nodes (zero on step 0 advection, values at rec 1):
    # Wait: use 2 records with u=0 at rec 0 so particles do not move during step 0, and target u,
    # thetao at rec 1 (the step-end instant of step 0)!
    case = _case_2d_const(n_time=3, u=0.0, v=0.0, thetao=3.0)
    lon_n = np.asarray(case.mesh.nodes_lon)
    lat_n = np.asarray(case.mesh.nodes_lat)
    u_arr = np.zeros_like(case.ds["unod"].values)
    t_arr = np.full_like(case.ds["thetao"].values, 3.0)
    # Set values at record 1 (end of step 0):
    #   cell (0,0) [lon<5, lat<5]: u=0.5, thetao=3.0 (valid)
    #   cell (1,0) [lon>=5, lat<5]: u=0.5, thetao=NaN (invalid)
    #   cell (0,1) [lon<5, lat>=5]: u=7.5, thetao=3.0 (beyond)
    #   cell (1,1) [lon>=5, lat>=5]: u=0.25, thetao=4.0 (valid)
    u_arr[1, (lon_n < 5.0) & (lat_n < 5.0)] = 0.5
    u_arr[1, (lon_n >= 5.0) & (lat_n < 5.0)] = 0.5
    u_arr[1, (lon_n < 5.0) & (lat_n >= 5.0)] = 7.5
    u_arr[1, (lon_n >= 5.0) & (lat_n >= 5.0)] = 0.25
    t_arr[1, (lon_n >= 5.0) & (lat_n < 5.0)] = np.nan
    t_arr[1, (lon_n >= 5.0) & (lat_n >= 5.0)] = 4.0
    case.ds["unod"] = (("time", "nod2"), u_arr)
    case.ds["thetao"] = (("time", "nod2"), t_arr, {"units": "degC"})

    # 2-layer labels on 2x2 grid (lat, lon):
    #   layer 0: [[0, 1], [1, -1]]  -> cell(0,0)->0, cell(1,0)->1, cell(0,1)->1, cell(1,1)->outside(-1)
    #   layer 1: [[-1, 0], [0, 1]]  -> cell(0,0)->outside(-1), cell(1,0)->0, cell(0,1)->0, cell(1,1)->1
    lab_data = np.array([
        [[0, 1], [1, -1]],
        [[-1, 0], [0, 1]],
    ], dtype=np.int32)
    lab_file = _write_labels(tmp_path / "lab.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], lab_data)

    # 5 particles (n=5 != L=2 so cidx[valid] raises IndexError):
    #   pt0, pt1 in (0,0) valid (u=0.5 -> I=500);
    #   pt2 in (1,0) invalid (thetao NaN);
    #   pt3 in (0,1) beyond (u=7.5);
    #   pt4 in (1,1) valid (u=0.25 -> I=250)
    # Place each well away from lon=5, lat=5 so all surrounding triangle nodes are in the same quadrant.
    init = _state([3.7, 4.1, 6.1, 3.8, 6.2], [3.7, 4.1, 3.8, 6.2, 6.2])
    section = {
        "beyond_max": "count",
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "grids": {"g": GRID_DEF},
        "labels": {"lab": {"grid": "g", "file": lab_file, "var": "label"}},
        "items": [
            {
                "name": "by_lab", "type": "sums", "by": ["label"], "labels": "lab",
                "quantities": ["u", "thetao"], "products": [["u", "u"]],
            },
            {
                "name": "by_cell", "type": "sums", "by": ["cell"], "grid": "g",
                "quantities": ["u", "thetao"], "products": [["u", "u"]],
            },
        ],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=1)
    res = open_statistics(str(store))
    dl = res.items["by_lab"]
    dc = res.items["by_cell"]

    # Layer 0: label 0 gets pt0,pt1 (2 valid, sum_u=1000); label 1 gets pt2 (invalid) + pt3 (beyond);
    #          outside gets pt4 (1)
    # Layer 1: label 0 gets pt2 (invalid) + pt3 (beyond); label 1 gets pt4 (1 valid, sum_u=250);
    #          outside gets pt0,pt1 (2)
    assert dl["n"].dims == ("layer", "label")
    assert dl["n"].values.tolist() == [[2, 0], [0, 1]]
    assert dl["invalid"].values.tolist() == [[0, 1], [1, 0]]
    assert dl["beyond"].values.tolist() == [[0, 1], [1, 0]]
    assert dl["sum_u"].values.tolist() == [[1000, 0], [0, 250]]
    assert dl["sum_u__u"].values.tolist() == [[2 * 500 * 500, 0], [0, 250 * 250]]
    assert dl["outside"].values.tolist() == [1, 2]

    # Cell item totals: 3 valid (pt0, pt1, pt4), 1 invalid (pt2), 1 beyond (pt3), 0 outside
    assert int(dc["n"].sum()) == 3
    assert int(dc["invalid"].sum()) == 1
    assert int(dc["beyond"].sum()) == 1
    assert int(dc["sum_u"].sum()) == 1250
    assert int(dc["outside"]) == 0
    # Every layer's total (n + invalid + beyond + outside) equals the cell total (5)
    for k in range(2):
        total_k = (int(dl["n"].isel(layer=k).sum()) + int(dl["invalid"].isel(layer=k).sum())
                   + int(dl["beyond"].isel(layer=k).sum()) + int(dl["outside"].isel(layer=k)))
        assert total_k == 5


def test_weighted_label_item_with_two_layers(tmp_path):
    case = _case_2d_const(n_time=3, u=0.0, v=0.0, thetao=3.0)
    lon_n = np.asarray(case.mesh.nodes_lon)
    lat_n = np.asarray(case.mesh.nodes_lat)
    u_arr = np.zeros_like(case.ds["unod"].values)
    t_arr = np.full_like(case.ds["thetao"].values, 3.0)
    u_arr[1, (lon_n < 5.0) & (lat_n < 5.0)] = 0.5
    u_arr[1, (lon_n >= 5.0) & (lat_n < 5.0)] = 0.5
    u_arr[1, (lon_n < 5.0) & (lat_n >= 5.0)] = 7.5
    u_arr[1, (lon_n >= 5.0) & (lat_n >= 5.0)] = 0.25
    t_arr[1, (lon_n >= 5.0) & (lat_n < 5.0)] = np.nan
    case.ds["unod"] = (("time", "nod2"), u_arr)
    case.ds["thetao"] = (("time", "nod2"), t_arr, {"units": "degC"})

    lab_data = np.array([
        [[0, 1], [1, -1]],
        [[-1, 0], [0, 1]],
    ], dtype=np.int32)
    lab_file = _write_labels(tmp_path / "lab_w.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], lab_data)

    init = _state([3.7, 4.1, 6.1, 3.8, 6.2], [3.7, 4.1, 3.8, 6.2, 6.2])
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # total = 15.0
    section = {
        "beyond_max": "count",
        "variables": ["thetao"],
        "weights": {"quantum": 0.1, "units": "Sv"},
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "grids": {"g": GRID_DEF},
        "labels": {"lab": {"grid": "g", "file": lab_file, "var": "label"}},
        "items": [{
            "name": "wl", "type": "sums", "by": ["label"], "labels": "lab",
            "quantities": ["u", "thetao"], "products": [["u", "u"]], "weighted": True,
        }],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=1,
                         particle_weights=weights)
    ds = open_statistics(str(store)).items["wl"]

    # Per-layer weight conservation: n_weight + invalid_weight + beyond_weight + outside_weight
    # equals the sum of the weights of the counted samples (15.0 in each layer).
    per_layer_totals = [
        float(ds["n_weight"].isel(layer=k).sum())
        + float(ds["invalid_weight"].isel(layer=k).sum())
        + float(ds["beyond_weight"].isel(layer=k).sum())
        + float(ds["outside_weight"].isel(layer=k))
        for k in range(2)
    ]
    np.testing.assert_allclose(per_layer_totals, [float(weights.sum())] * 2,
                               rtol=0, atol=1e-12)
    # Layer 0: label 0 valid (1+2=3), label 1 invalid (3) + beyond (4), outside (5).
    # Layer 1: label 0 invalid (3) + beyond (4), label 1 valid (5), outside (1+2=3).
    np.testing.assert_allclose(ds["n_weight"].values, [[3.0, 0.0], [0.0, 5.0]],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["invalid_weight"].values, [[0.0, 3.0], [3.0, 0.0]],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["beyond_weight"].values, [[0.0, 4.0], [4.0, 0.0]],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["wmean_u"].values[[0, 1], [0, 1]], [0.5, 0.25],
                               rtol=0, atol=1e-12)


def test_eddy_only_item_does_not_apply_the_bound_of_u(tmp_path):
    # u = 7.5 (beyond u.max = 6.0), u_ref = 5.0 (inside u.max = 6.0):
    # eddy = 2.5 (I = 2500, inside u_eddy.max = 12.0). An eddy-only item must NOT stop under refuse.
    case = _case_2d_const(n_time=3, u=0.0, v=0.0, thetao=None)
    u = np.zeros_like(case.ds["unod"].values)
    u[1, :] = 7.5
    case.ds["unod"] = (("time", "nod2"), u)
    ref_file = _write_reference(tmp_path / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], 5.0, 0.0)
    init = _state([5.0], [5.0])
    section = {
        "beyond_max": "refuse",
        "grids": {"g": GRID_DEF},
        "references": {"r": {"grid": "g", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
        "items": [{
            "name": "e", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u_eddy"],
            "reference": "r",
        }],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path / "ok", n_steps=1)
    ds = open_statistics(str(store)).items["e"]
    assert int(ds["n"].sum()) == 1
    assert int(ds["sum_u_eddy"].sum()) == 2500

    # When u_eddy ITSELF exceeds u_eddy.max (18.0 - 5.0 = 13.0 > 12.0), refuse DOES stop.
    u[1, :] = 18.0
    case.ds["unod"] = (("time", "nod2"), u)
    with pytest.raises(ValueError, match=r"statistics item 'e'.*'u_eddy'.*13\.0.*step 0"):
        _run_sums(case, init, _numerics(), section, tmp_path / "bad", n_steps=1)


def test_eddy_sample_that_does_not_fit_int64_is_beyond(tmp_path):
    case = _case_2d_const(n_time=3, u=0.0, v=0.0, thetao=None)
    u = np.zeros_like(case.ds["unod"].values)
    u[1, :] = 1e20  # end of step 0; particle does not move on step 0 (record 0 has u=0)
    case.ds["unod"] = (("time", "nod2"), u)
    ref_file = _write_reference(tmp_path / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], 0.0, 0.0)
    init = _state([5.0], [5.0])
    section = {
        "beyond_max": "count",
        "grids": {"g": GRID_DEF},
        "references": {"r": {"grid": "g", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
        "items": [{
            "name": "e", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u_eddy"],
            "products": [["u_eddy", "u_eddy"]],
            "reference": "r",
        }],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=1)
    ds = open_statistics(str(store)).items["e"]
    assert int(ds["beyond"].sum()) == 1
    assert int(ds["n"].sum()) == 0
    assert int(ds["sum_u_eddy"].sum()) == 0
    assert int(ds["sum_u_eddy__u_eddy"].sum()) == 0


# ---------------------------------------------------------------------------
# Sampling schedule, weights and decoding
# ---------------------------------------------------------------------------

def test_every_steps_and_follow_up(tmp_path):
    case = _case_2d_const(n_time=12, u=0.1, v=0.0, thetao=None, calendar="proleptic_gregorian")
    init = _state(LON, LAT)
    section = {
        "grids": {"g": GRID_DEF},
        "windows": {"d": {"every": "1D"}},
        "items": [
            {
                "name": "c", "type": "counts", "by": ["cell", "window"], "grid": "g",
                "window": "d", "every_steps": 2, "min_follow_up_days": 0.1,
            },
            {
                "name": "s", "type": "sums", "by": ["cell", "window"], "grid": "g",
                "window": "d", "every_steps": 2, "min_follow_up_days": 0.1,
                "quantities": ["u"],
            },
        ],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=8)
    res = open_statistics(str(store))
    dc, ds = res.items["c"], res.items["s"]
    np.testing.assert_array_equal(ds["n"].values, dc["count"].values)
    np.testing.assert_array_equal(ds["outside"].values, dc["outside"].values)
    np.testing.assert_array_equal(ds["steps_in_window"].values, dc["steps_in_window"].values)
    assert ds.attrs["every_steps"] == 2
    assert ds.attrs["sample_phase"] == dc.attrs["sample_phase"]
    assert ds.attrs["last_counted_g"] == dc.attrs["last_counted_g"]
    assert int(ds["n"].sum()) > 0
    assert int(ds["n"].sum()) < 6 * 8


def test_backward_run_keeps_flow_sense_velocities_and_positive_age(tmp_path):
    # Backward run (time direction -1): sampled velocities stay in flow sense
    # (u = +0.25, v = -0.1) and age is positive in the run's direction.
    # With n_time=8 (start at record 7 -> phase = 7 % 3 = 1) and every_steps=3,
    # backward sampling hits global steps g = 0 (age 1, bin 0) and g = 3 (age 4, bin 1).
    case = _case_2d_const(n_time=8, u=0.25, v=-0.1, thetao=None, calendar="proleptic_gregorian")
    init = _state([5.3, 5.5], [5.3, 5.5])
    section = {
        "grids": {"g": GRID_DEF},
        "windows": {"d": {"every": "1D"}},
        "age_bins": {"a": {"every_days": 0.1, "max_days": 1.0}},
        "items": [
            {
                "name": "c", "type": "counts", "by": ["cell", "window", "age"],
                "grid": "g", "window": "d", "age_bins": "a", "every_steps": 3,
            },
            {
                "name": "s", "type": "sums", "by": ["cell", "window", "age"],
                "grid": "g", "window": "d", "age_bins": "a", "every_steps": 3,
                "quantities": ["u", "v", "age"], "products": [["u", "age"]],
            },
        ],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=5, direction=-1)
    res = open_statistics(str(store))
    dc, ds = res.items["c"], res.items["s"]
    assert int(ds["n"].sum()) == 4
    np.testing.assert_array_equal(ds["n"].values, dc["count"].values)
    mask = ds["n"].values > 0
    np.testing.assert_allclose(ds["mean_u"].values[mask], 0.25, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["mean_v"].values[mask], -0.1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["mean_age"].values[mask], [1.0, 4.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["moment_u__age"].values[mask], [0.25, 1.0], rtol=0, atol=1e-12)


def test_weighted_sums_stay_integers_and_decode(tmp_path):
    # Two particles in the same cell with different weights and different thetao/u,
    # plus a constant-thetao check.
    case = _case_2d_const(n_time=6, u=0.25, v=0.0, thetao=3.21)
    init = _state(LON, LAT)
    weights = np.array([0.2, 0.5, 1.0, 1.5, 2.0, 0.8])
    section = {
        "weights": {"quantum": 0.1, "units": "Sv"},
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u", "thetao"],
            "products": [["u", "u"], ["u", "thetao"]],
            "weighted": True,
        }],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path / "const", n_steps=4,
                         particle_weights=weights)
    raw = read_generation(str(store))["dense"]["m"]
    assert raw["wsum_thetao"][0].dtype == np.int64
    assert raw["wsum_u"][0].dtype == np.int64
    assert raw["wsum_u__thetao"][0].dtype == np.int64
    assert raw["n_weight"][0].dtype == np.int64
    ds = open_statistics(str(store)).items["m"]
    assert ds["wsum_thetao"].dtype == np.int64
    assert ds["n_weight"].dtype == np.float64
    assert ds["n_weight"].attrs["units"] == "Sv"
    np.testing.assert_allclose(ds["n_weight"].sum().item(), weights.sum() * 4, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["wmean_thetao"].values[ds["n"].values > 0], 3.21,
                               rtol=0, atol=1e-12)

    # Non-uniform values and weights in one bin: weighted mean/moment/cov != unweighted
    case2 = _case_2d_const(n_time=3, u=0.0, v=0.0, thetao=0.0)
    lon_n = np.asarray(case2.mesh.nodes_lon)
    u2 = np.zeros_like(case2.ds["unod"].values)
    t2 = np.zeros_like(case2.ds["thetao"].values)
    u2[1, lon_n < 5.0] = 0.2
    u2[1, lon_n >= 5.0] = 0.6
    t2[1, lon_n < 5.0] = 10.0
    t2[1, lon_n >= 5.0] = 20.0
    case2.ds["unod"] = (("time", "nod2"), u2)
    case2.ds["thetao"] = (("time", "nod2"), t2, {"units": "degC"})
    # One cell covering the whole domain [3, 7] x [3, 7]; p0 (weight 1.0) at lon=4, p1 (weight 3.0) at lon=6
    init2 = _state([4.0, 6.0], [5.0, 5.0])
    sec2 = dict(section, grids={"g": {"lonlat": {"lon": [3.0, 7.0, 4.0], "lat": [3.0, 7.0, 4.0]}}})
    store2, _ = _run_sums(case2, init2, _numerics(), sec2, tmp_path / "nonunif", n_steps=1,
                          particle_weights=np.array([1.0, 3.0]))
    ds2 = open_statistics(str(store2)).items["m"]
    # Unweighted: mean_u = 0.4, mean_thetao = 15, cov_u__thetao = (0.2*10+0.6*20)/2 - 0.4*15 = 1.0
    # Weighted (q = [10, 30]): wmean_u = (1*0.2 + 3*0.6)/4 = 0.5, wmean_thetao = 17.5,
    #   wmoment_u__u = (1*0.04 + 3*0.36)/4 = 0.28, wcov_u__u = 0.28 - 0.25 = 0.03,
    #   wmoment_u__thetao = (1*2 + 3*12)/4 = 9.5, wcov_u__thetao = 9.5 - 0.5*17.5 = 0.75
    np.testing.assert_allclose(ds2["mean_u"].values, [0.4], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds2["wmean_u"].values, [0.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds2["wmean_thetao"].values, [17.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds2["wmoment_u__u"].values, [0.28], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds2["wcov_u__u"].values, [0.03], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds2["wmoment_u__thetao"].values, [9.5], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds2["wcov_u__thetao"].values, [0.75], rtol=0, atol=1e-12)

    # Cancelling weights (+1.0, -1.0 -> n_weight == 0): wmean/wmoment/wcov are NaN while mean is finite
    store3, _ = _run_sums(case2, init2, _numerics(), sec2, tmp_path / "cancel", n_steps=1,
                          particle_weights=np.array([1.0, -1.0]))
    ds3 = open_statistics(str(store3)).items["m"]
    assert int(ds3["n"].values[0]) == 2
    assert ds3["n_weight"].values[0] == 0.0
    np.testing.assert_allclose(ds3["mean_u"].values, [0.4], rtol=0, atol=1e-12)
    for var in ("wmean_u", "wmean_thetao", "wmoment_u__u", "wcov_u__u",
                "wmoment_u__thetao", "wcov_u__thetao"):
        assert np.isnan(ds3[var].values[0])


def test_decoded_means_and_covariances(tmp_path):
    # Two populated bins + one empty bin (2x2 grid: 3 cells of 4 used? Let's use 3 lon cells x 1 lat)
    # Build two steps where particles do not move (u=0 on step 0, wait: sample at record 1 and 2?
    # Even simpler: 1 step with two particles per bin at record 1, u=0 at record 0 so they stay put).
    case = _case_2d_const(n_time=3, u=0.0, v=0.0, thetao=0.0)
    lon_n = np.asarray(case.mesh.nodes_lon)
    lat_n = np.asarray(case.mesh.nodes_lat)
    u = np.zeros_like(case.ds["unod"].values)
    t = np.zeros_like(case.ds["thetao"].values)
    # Cell 0 ([3,5)x[3,5)): south half lat<4 has (u=0.2, t=10), north half lat>=4 has (u=0.6, t=14)
    # Cell 1 ([5,7)x[3,5)): south half lat<4 has (u=-0.1, t=20), north half lat>=4 has (u=0.3, t=16)
    # Cell 2 ([3,5)x[5,7)) and Cell 3 ([5,7)x[5,7)): empty (n == 0)
    u[1, (lon_n < 5.0) & (lat_n < 4.0)] = 0.2
    u[1, (lon_n < 5.0) & (lat_n >= 4.0)] = 0.6
    u[1, (lon_n >= 5.0) & (lat_n < 4.0)] = -0.1
    u[1, (lon_n >= 5.0) & (lat_n >= 4.0)] = 0.3
    t[1, (lon_n < 5.0) & (lat_n < 4.0)] = 10.0
    t[1, (lon_n < 5.0) & (lat_n >= 4.0)] = 14.0
    t[1, (lon_n >= 5.0) & (lat_n < 4.0)] = 20.0
    t[1, (lon_n >= 5.0) & (lat_n >= 4.0)] = 16.0
    case.ds["unod"] = (("time", "nod2"), u)
    case.ds["thetao"] = (("time", "nod2"), t, {"units": "degC"})
    # Place each particle well inside its sub-region (away from boundaries 4.0 and 5.0)
    init = _state([3.7, 3.7, 6.2, 6.2], [3.3, 4.7, 3.3, 4.7])
    section = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u", "thetao"],
            "products": [["u", "u"], ["u", "thetao"]],
        }],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=1)
    ds = open_statistics(str(store)).items["m"]
    assert ds["n"].values.tolist() == [2, 2, 0, 0]
    # Cell 0: u in {0.2, 0.6} -> mean 0.4, moment_uu = (0.04+0.36)/2 = 0.20, cov_uu = 0.04
    #         t in {10, 14} -> mean 12, moment_ut = (2+8.4)/2 = 5.2, cov_ut = 5.2 - 4.8 = 0.4
    # Cell 1: u in {-0.1, 0.3} -> mean 0.1, moment_uu = (0.01+0.09)/2 = 0.05, cov_uu = 0.04
    #         t in {20, 16} -> mean 18, moment_ut = (-2+4.8)/2 = 1.4, cov_ut = 1.4 - 1.8 = -0.4
    np.testing.assert_allclose(ds["mean_u"].values[:2], [0.4, 0.1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["mean_thetao"].values[:2], [12.0, 18.0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["moment_u__u"].values[:2], [0.20, 0.05], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["cov_u__u"].values[:2], [0.04, 0.04], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["moment_u__thetao"].values[:2], [5.2, 1.4], rtol=0, atol=1e-12)
    np.testing.assert_allclose(ds["cov_u__thetao"].values[:2], [0.4, -0.4], rtol=0, atol=1e-12)
    for var in ("mean_u", "mean_thetao", "moment_u__u", "cov_u__u",
                "moment_u__thetao", "cov_u__thetao"):
        assert ds[var].dtype == np.float64
        assert np.all(np.isnan(ds[var].values[2:]))
    assert ds["mean_u"].attrs["units"] == "m s-1"
    assert ds["mean_thetao"].attrs["units"] == "degC"

    # Scalar (by: []) item and non-alphabetical product order [thetao, u]
    sec_scalar = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "items": [{
            "name": "all", "type": "sums", "by": [],
            "quantities": ["u", "thetao"],
            "products": [["thetao", "u"]],
        }],
    }
    store_s, _ = _run_sums(case, init, _numerics(), sec_scalar, tmp_path / "scalar", n_steps=1)
    dss = open_statistics(str(store_s)).items["all"]
    assert dss["n"].dims == () and int(dss["n"]) == 4
    assert "sum_thetao__u" in dss and "moment_thetao__u" in dss and "cov_thetao__u" in dss
    np.testing.assert_allclose(float(dss["mean_u"]), 0.25, rtol=0, atol=1e-12)
    np.testing.assert_allclose(float(dss["mean_thetao"]), 15.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(float(dss["moment_thetao__u"]), (2 + 8.4 - 2 + 4.8) / 4.0,
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(float(dss["cov_thetao__u"]),
                               (2 + 8.4 - 2 + 4.8) / 4.0 - 0.25 * 15.0, rtol=0, atol=1e-12)


# ---------------------------------------------------------------------------
# Headroom and 3-D refusals
# ---------------------------------------------------------------------------

def _preflight_only(case, init, section, tmp_path, *, dt: float = FILE_DT):
    numerics = _numerics(dt=dt)
    stats = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=4, numerics=numerics)
    stats.preflight(
        state=init, mesh=case.mesh, mode=case.mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=0, file_times=case.file_times,
        n_time_total=int(case.ds.sizes["time"]), on_exhausted="stop",
        temporal_interp=True, dt=float(dt), direction=1, start_step_i=0,
        n_steps=4, particle_offset=0, realization_id=0)
    return stats


def test_headroom_uses_the_axis_bounds(tmp_path):
    case = _case_2d_const(n_time=6, u=0.1, v=0.0, thetao=None, calendar="proleptic_gregorian")
    init = _state([5.0], [5.0])
    ref_file = _write_reference(tmp_path / "ref.nc", [3.0, 7.0, 2.0], [3.0, 7.0, 2.0], 0.0, 0.0)
    base = {
        "headroom": {"particles": 20_000_000, "steps": 9000},
        "grids": {"g": GRID_DEF},
        "windows": {"d": {"every": "1D"}},
        "age_bins": {"a": {"every_days": 1.0, "max_days": 10.0}},
        "references": {"r": {"grid": "g", "file": ref_file, "u": "u_ref", "v": "v_ref"}},
    }
    item = {
        "name": "e", "type": "sums", "by": ["cell"], "grid": "g",
        "quantities": ["u_eddy"], "products": [["u_eddy", "u_eddy"]], "reference": "r",
    }
    # by: [cell] alone -> 2e7 * 9000 * 12000^2 = 2.592e19 >= 2^63 -> refused
    with pytest.raises(ValueError, match=r"statistics item 'e'.*'sum_u_eddy__u_eddy'"):
        _preflight_only(case, init, dict(base, items=[item]), tmp_path)
    # by: [cell, window] (1D -> step_bound = 25) -> accepted
    _preflight_only(case, init, dict(base, items=[dict(item, by=["cell", "window"], window="d")]),
                    tmp_path)
    # by: [cell, age] (1 d -> step_bound = 25) -> accepted
    _preflight_only(case, init, dict(base, items=[dict(item, by=["cell", "age"], age_bins="a")]),
                    tmp_path)
    # by: [cell] with every_steps: 6 (step_bound = 1501) -> accepted
    _preflight_only(case, init, dict(base, items=[dict(item, every_steps=6)]), tmp_path)


def test_headroom_of_a_custom_scalar_in_preflight(tmp_path):
    case = _case_2d_const(n_time=6, u=0.1, v=0.0, thetao=3.21)
    init = _state([5.0], [5.0])
    section = {
        "headroom": {"particles": 20_000_000, "steps": 9000},
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 1e-6, "max": 50.0}},
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "t", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["thetao"], "products": [["thetao", "thetao"]],
        }],
    }
    with pytest.raises(ValueError, match=r"statistics\.quantities\.thetao\.quantum >= ") as exc:
        _preflight_only(case, init, section, tmp_path)
    m = re.search(r"statistics\.quantities\.thetao\.quantum >= ([^\s,]+)", str(exc.value))
    assert m is not None, str(exc.value)
    advised = float(m.group(1))
    fixed = dict(section, quantities={"thetao": {"quantum": advised, "max": 50.0}})
    _preflight_only(case, init, fixed, tmp_path)


def test_sums_need_3d_for_w_and_z(tmp_path):
    case2 = _case_2d_const(n_time=6, u=0.1, v=0.0, thetao=None)
    for q in ("w", "z"):
        section = {
            "grids": {"g": GRID_DEF},
            "items": [{
                "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
                "quantities": [q],
            }],
        }
        with pytest.raises(ValueError, match=rf"{q} needs a 3-D run"):
            synth.stats_for(section, case2, tmp_path, n_particles=2, planned_steps=4,
                            numerics=_numerics())

    # 3-D z-level run accepts w and z and accumulates exact sums
    case3 = synth.case_3d(n_time=6)
    case3.ds["unod"] = xr.zeros_like(case3.ds["unod"])
    case3.ds["vnod"] = xr.zeros_like(case3.ds["vnod"])
    # Constant w = -0.002 m/s (FESOM2 w is positive UP, sampler returns positive DOWN = +0.002 -> I=1000)
    case3.ds["w"] = xr.full_like(case3.ds["w"], -0.002)
    init3 = _state([5.0], [5.0], z=[20.0])
    section3 = {
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["w", "z"],
        }],
    }
    store3, _ = _run_sums(case3, init3, _numerics(), section3, tmp_path, n_steps=2)
    ds3 = open_statistics(str(store3)).items["m"]
    assert int(ds3["n"].sum()) == 2
    assert int(ds3["sum_w"].sum()) == 1000 * 2
    assert int(ds3["sum_z"].sum()) > 0


# ---------------------------------------------------------------------------
# Agreement with counts and attributes
# ---------------------------------------------------------------------------

def test_n_equals_the_counts_item(tmp_path):
    case = _case_2d_const(n_time=10, u=0.2, v=-0.05, thetao=3.21, calendar="proleptic_gregorian")
    # Include one particle outside the item's grid to check outside equality too
    init = _state(np.append(LON, 6.9), np.append(LAT, 6.9))
    section = {
        "variables": ["thetao"],
        "quantities": {"thetao": {"quantum": 0.01, "max": 50.0}},
        "grids": {"g": {"lonlat": {"lon": [3.5, 6.5, 1.5], "lat": [3.5, 6.5, 1.5]}}},
        "windows": {"d": {"every": "1D"}},
        "items": [
            {"name": "c", "type": "counts", "by": ["cell", "window"], "grid": "g", "window": "d"},
            {
                "name": "s", "type": "sums", "by": ["cell", "window"], "grid": "g", "window": "d",
                "quantities": ["u", "v", "thetao"], "products": [["u", "v"]],
            },
        ],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=6)
    res = open_statistics(str(store))
    dc, ds = res.items["c"], res.items["s"]
    np.testing.assert_array_equal(ds["n"].values, dc["count"].values)
    np.testing.assert_array_equal(ds["outside"].values, dc["outside"].values)
    np.testing.assert_array_equal(ds["steps_in_window"].values, dc["steps_in_window"].values)
    assert int(ds["outside"]) > 0


def test_attributes_carry_quanta_and_the_rounding_term(tmp_path):
    case = _case_2d_const(n_time=6, u=0.25, v=-0.1, thetao=3.21, so=35.0)
    init = _state([5.0], [5.0])
    section = {
        "beyond_max": "count",
        "variables": ["thetao", "so"],
        "quantities": {
            "thetao": {"quantum": 0.01, "max": 50.0},
            "so": {"quantum": 0.01, "max": 50.0},
        },
        "grids": {"g": GRID_DEF},
        "items": [{
            "name": "m", "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u", "thetao", "so", "age"],
        }],
    }
    store, _ = _run_sums(case, init, _numerics(), section, tmp_path, n_steps=4)
    ds = open_statistics(str(store)).items["m"]
    assert ds.attrs["measure"] == "particle-step sums"
    assert ds.attrs["beyond_max"] == "count"
    assert ds.attrs["reference"] is None
    assert ds.attrs["every_steps"] == 1
    assert "sample_phase" not in ds.attrs
    assert ds.attrs["min_follow_up_days"] is None
    assert ds.attrs["last_counted_g"] is None
    assert ds.attrs["quantities"]["u"] == {"quantum": 1e-3, "max": 6.0, "units": "m s-1"}
    assert ds.attrs["quantities"]["thetao"] == {"quantum": 0.01, "max": 50.0, "units": "degC"}
    assert ds.attrs["quantities"]["so"] == {"quantum": 0.01, "max": 50.0, "units": None}
    assert ds.attrs["quantities"]["age"]["quantum"] == 1.0
    assert ds.attrs["quantities"]["age"]["units"] == "steps"
    assert ds.attrs["rounding_term"]["u"] == pytest.approx(1e-3 ** 2 / 12.0, rel=0, abs=0)
    assert ds.attrs["rounding_term"]["thetao"] == pytest.approx(0.01 ** 2 / 12.0, rel=0, abs=0)
    assert "units" not in ds["mean_so"].attrs
