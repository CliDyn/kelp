"""Every-step NumPy oracle checks for ``pair_separation`` items.

Each scenario runs the tracker at ``output_freq: 1`` with a ``statistics:``
section containing ``pair_separation`` items, then recomputes every dense
array, coordinate, pair table and canonical passage row independently from the
trajectory records, the cluster ids and the groups file via
:func:`tests._stats_oracle.oracle`.

* Unrotated cases (2-D forward/backward, 3-D forward, 3-D backward delayed with
  beaching and resuspension): integers, ``(g, frac)``, ordinals and the table's
  ``last_frac`` match bit for bit.
* Rotated 3-D case: every separation at an age is checked to lie at least 1 m
  from every bin edge and half-quantum, and every step-end separation at least
  1 m from every scale; integers, ``g``, ordinals and the table's integers
  match exactly, and ``frac`` / ``last_frac`` match to ``1e-6``.
"""
from __future__ import annotations

import dataclasses
import math
import shutil
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import BeachingConfig, MeshConfig, ModeConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from tests import _stats_oracle as O
from tests import _stats_synth as synth
from tests._bitwise import assert_bitwise

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)


# ---------------------------------------------------------------------------
# Helpers: groups file, store reader, comparisons
# ---------------------------------------------------------------------------

def _write_groups(path: Path, values: np.ndarray) -> str:
    """Write a per-particle NetCDF groups file for ``0 .. N - 1``."""
    arr = np.asarray(values, dtype=np.int32)
    distinct = np.unique(arr).astype(np.int32)
    ds = xr.Dataset(
        {
            "particle": ("row", np.arange(arr.size, dtype=np.int64)),
            "grp": ("row", arr),
        },
        attrs={"group_values": distinct},
    )
    ds.to_netcdf(path)
    return str(path)


def _store_view(path: Path, *, verify: bool = True) -> dict:
    """Read latest generation, tables and canonical rows of a statistics store."""
    from kelp.statistics.store import iter_canonical_rows, read_generation

    gen = read_generation(str(path), verify=verify)
    rows: Dict[str, Dict[str, np.ndarray]] = {}
    for sid in gen["record"].get("rows", {}):
        blocks = list(iter_canonical_rows(str(path), sid))
        cols = [c for c, _ in gen["record"]["streams"][sid]["columns"]]
        dtypes = dict(gen["record"]["streams"][sid]["columns"])
        rows[sid] = {
            c: (np.concatenate([b[c] for b in blocks]) if blocks
                else np.zeros(0, dtype=np.dtype(dtypes[c])))
            for c in cols
        }
    return {"gen": gen, "rows": rows}


def _same_values(got: np.ndarray, want: np.ndarray, name: str) -> None:
    got, want = np.asarray(got), np.asarray(want)
    if want.dtype.kind in "US":
        assert got.astype(str).tolist() == want.astype(str).tolist(), name
    elif want.dtype.kind == "b":
        assert got.astype(bool).tolist() == want.astype(bool).tolist(), name
    elif want.dtype.kind == "f":
        assert_bitwise(got.astype(np.float64), want.astype(np.float64), name)
    else:
        assert got.dtype.kind in "iu", (name, got.dtype)
        assert got.astype(np.int64).tolist() == want.astype(np.int64).tolist(), name


def assert_store_equals_oracle(view: dict, orc: dict, *, rotated: bool = False) -> None:
    """Compare every dense array, coordinate, pair table and passage row.

    Unrotated runs compare integers and floats bit for bit.  Rotated runs
    compare integers, ``g``, ordinals and table integers exactly, and
    ``frac`` / ``last_frac`` to ``1e-6``.
    """
    gen = view["gen"]
    assert sorted(gen["dense"]) == sorted(orc["dense"])
    for item, arrays in orc["dense"].items():
        assert sorted(gen["dense"][item]) == sorted(arrays), item
        for name, (want, dims) in arrays.items():
            got, got_dims = gen["dense"][item][name]
            assert tuple(got_dims) == tuple(dims), (item, name, got_dims, dims)
            assert_bitwise(got, want, f"{item}.{name}")
        assert sorted(gen["coords"][item]) == sorted(orc["coords"][item]), item
        for name, want in orc["coords"][item].items():
            _same_values(gen["coords"][item][name][0], want, f"{item}.{name}")

    assert sorted(gen["tables"]) == sorted(orc["tables"])
    for item, cols in orc["tables"].items():
        assert sorted(gen["tables"][item]) == sorted(cols), item
        for name, want in cols.items():
            got = gen["tables"][item][name][0]
            if rotated and np.asarray(want).dtype.kind == "f":
                assert name == "last_frac", (item, name)
                np.testing.assert_allclose(
                    got, want, rtol=0.0, atol=1e-6, equal_nan=True,
                    err_msg=f"tables {item}.{name}",
                )
            else:
                assert_bitwise(got, want, f"tables {item}.{name}")

    assert sorted(view["rows"]) == sorted(orc["rows"])
    for sid, cols in orc["rows"].items():
        assert list(view["rows"][sid]) == list(cols), sid
        for name, want in cols.items():
            got = view["rows"][sid][name]
            if rotated and np.asarray(want).dtype.kind == "f":
                assert name == "frac", (sid, name)
                np.testing.assert_allclose(
                    got, want, rtol=0.0, atol=1e-6, equal_nan=True,
                    err_msg=f"rows {sid}.{name}",
                )
            else:
                assert_bitwise(got, want, f"rows {sid}.{name}")


def _assert_stores_identical(view_a: dict, view_b: dict) -> None:
    """Assert two store views have identical dense arrays, coords, tables and rows."""
    ga, gb = view_a["gen"], view_b["gen"]
    assert sorted(ga["dense"]) == sorted(gb["dense"])
    for item in gb["dense"]:
        assert sorted(ga["dense"][item]) == sorted(gb["dense"][item]), item
        for name, (want, dims) in gb["dense"][item].items():
            got, got_dims = ga["dense"][item][name]
            assert tuple(got_dims) == tuple(dims), (item, name, got_dims, dims)
            assert_bitwise(got, want, f"{item}.{name}")
        assert sorted(ga["coords"][item]) == sorted(gb["coords"][item]), item
        for name, (want, _d) in gb["coords"][item].items():
            _same_values(ga["coords"][item][name][0], want, f"{item}.{name}")
    assert sorted(ga["tables"]) == sorted(gb["tables"])
    for item in gb["tables"]:
        assert sorted(ga["tables"][item]) == sorted(gb["tables"][item]), item
        for name, (want, _d) in gb["tables"][item].items():
            assert_bitwise(ga["tables"][item][name][0], want, f"tables {item}.{name}")
    assert sorted(view_a["rows"]) == sorted(view_b["rows"])
    for sid in view_b["rows"]:
        assert list(view_a["rows"][sid]) == list(view_b["rows"][sid]), sid
        for name, want in view_b["rows"][sid].items():
            assert_bitwise(view_a["rows"][sid][name], want, f"rows {sid}.{name}")


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _apply_shear_2d(case: synth.Case, direction: int) -> synth.Case:
    """Linear shear/strain node velocity field that stretches pairs in both directions."""
    ds = case.ds.copy(deep=True)
    lon = np.asarray(case.mesh.nodes_lon, dtype=np.float64)
    lat = np.asarray(case.mesh.nodes_lat, dtype=np.float64)
    s = float(direction)
    # In backward runs particles move with -u, -v, so flip the strain sign to
    # keep strong pair separation across multiple FSLE scales in both directions.
    u_nod = 0.20 + s * (0.90 * (lon - 5.0) + 1.60 * (lat - 5.0))
    v_nod = 0.05 + s * (0.50 * (lon - 5.0) + 0.80 * (lat - 5.0))
    n_time = int(ds.sizes["time"])
    ds["unod"] = (("time", "nod2"), np.broadcast_to(u_nod[None, :], (n_time, lon.size)).copy())
    ds["vnod"] = (("time", "nod2"), np.broadcast_to(v_nod[None, :], (n_time, lon.size)).copy())
    return dataclasses.replace(case, ds=ds)


def _build_dim2_case(tmp: Path, direction: int) -> dict:
    case = _apply_shear_2d(
        synth.case_2d(n_time=28, calendar="proleptic_gregorian", node_velocity=True),
        direction,
    )
    edge_lon = 6.94 if direction > 0 else 3.06
    # (lon, lat, release_step, cluster_id, group_value)
    rows = [
        # Cluster 1 (size 2, r=0): d_rel ~ 2.2 km (> 1 km scale -> k0=1), crosses close scales
        (4.60, 4.90, 0, 1, 10),
        (4.60, 4.92, 0, 1, 10),
        # Cluster 2 (size 3, r=0): 3 pairs, spans larger separations -> hist_outside and beyond
        (4.40, 4.50, 0, 2, 20),
        (4.52, 4.65, 0, 2, 20),
        (4.68, 4.82, 0, 2, 20),
        # Cluster 3 (size 4, r=2): 6 pairs, delayed release
        (4.80, 5.10, 2, 3, 10),
        (4.81, 5.13, 2, 3, 10),
        (4.84, 5.18, 2, 3, 10),
        (4.88, 5.25, 2, 3, 10),
        # Cluster 4 (size 2, r=0): one member exits the mesh -> OUTSIDE closure
        (edge_lon, 5.10, 0, 4, 20),
        (5.00, 5.10, 0, 4, 20),
        # Cluster 5 (size 2, r=0): outside cohort release_label box (lat < 4.0) -> no_cohort
        (4.70, 3.45, 0, 5, 10),
        (4.70, 3.52, 0, 5, 10),
        # Cluster 6 (size 2, r=12): late release -> censored at last age (age 14 steps)
        (4.90, 4.70, 12, 6, 20),
        (4.93, 4.76, 12, 6, 20),
        # Cluster 7 (size 2, r=20): never released within 16 steps -> started=0
        (5.10, 5.00, 20, 7, 10),
        (5.12, 5.04, 20, 7, 10),
        # Unpaired particles (cluster_id = 0)
        (4.50, 5.50, 0, 0, 10),
        (5.50, 4.50, 2, 0, 20),
    ]
    lon, lat, rel_f, cid_f, grp_f = (np.array(c, dtype=np.float64) for c in zip(*rows))
    rel = rel_f.astype(np.int32)
    pair_ids = cid_f.astype(np.int64)
    groups = grp_f.astype(np.int32)
    status = np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32)
    init = make_state(lon, lat).replace(
        release_step=rel, status=status,
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    numerics = NumericsConfig(
        dt=3600.0, integrator="rk2", uv_interp="barycentric",
        temporal_interp=True, output_freq=1,
    )
    n_steps = 16
    grp_file = _write_groups(tmp / "groups_2d.nc", groups)
    scales = [1.0, 3.0, 5.0, 5.1, 8.0, 12.0, 15.0, 25.0, 45.0]
    ages = [2.0 / 24.0, 6.0 / 24.0, 14.0 / 24.0]
    section: Dict[str, Any] = {
        "pairs": {"max_cluster": 4},
        "groups": {"file": grp_file, "var": "grp"},
        "beyond_max": "count",
        "quantities": {"separation": {"quantum": 50.0, "max": 35000.0}},
        "grids": {
            "g_coh": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}},
        },
        "labels": {
            "in_domain": {"grid": "g_coh", "boxes": {"main": [3.0, 7.0, 4.0, 7.0]}},
        },
        "cohorts": {
            "by": ["release_time", "release_label"],
            "release_label": {"labels": "in_domain"},
        },
        "items": [
            {
                "name": "pair_full",
                "type": "pair_separation",
                "by": ["cohort", "group"],
                "ages_days": ages,
                "separation_bins_km": [0.0, 4.0, 12.0, 25.0],
                "moments": True,
                "scales_km": scales,
                "tau_bins_days": [0.0, 2.0 / 24.0, 6.0 / 24.0],
                "log": True,
            },
            {
                "name": "pair_scales",
                "type": "pair_separation",
                "scales_km": scales,
                "log": True,
            },
            {
                "name": "pair_moments",
                "type": "pair_separation",
                "by": ["group"],
                "ages_days": ages,
                "moments": True,
            },
        ],
    }
    return dict(
        case=case, init=init, numerics=numerics, n_steps=n_steps,
        direction=direction, three_d=False, rotated=False,
        section=section, pair_ids=pair_ids,
    )


def _build_dim3_fwd_case(tmp: Path) -> dict:
    from tests._gen_golden_3d import RUN_DT, _init_state

    case = synth.case_3d(n_time=20, calendar="proleptic_gregorian", node_velocity=True)
    ds = case.ds.copy(deep=True)
    lon = np.asarray(case.mesh.nodes_lon, dtype=np.float64)
    lat = np.asarray(case.mesh.nodes_lat, dtype=np.float64)
    sig = np.asarray(case.mesh.sigma, dtype=np.float64)
    zmid = 0.5 * (sig[:-1] + sig[1:])
    n_time = int(ds.sizes["time"])
    # Horizontal strain + depth shear + vertical oscillation: 3-D pairs track
    # horizontal separation only.
    u_3d = 0.15 + 1.2 * (lon[None, None, :] - 5.0) + 2.0 * (lat[None, None, :] - 5.0) - 0.004 * zmid[None, :, None]
    v_3d = 0.05 + 0.6 * (lon[None, None, :] - 5.0) + 1.2 * (lat[None, None, :] - 5.0) + 0.002 * zmid[None, :, None]
    ds["unod"] = (("time", "nz1", "nod2"), np.broadcast_to(u_3d, (n_time, zmid.size, lon.size)).copy())
    ds["vnod"] = (("time", "nz1", "nod2"), np.broadcast_to(v_3d, (n_time, zmid.size, lon.size)).copy())
    w_rec = 3.0e-3 * np.cos(2.0 * np.pi * np.arange(n_time) / 8.0)
    ds["w"][:] = w_rec[:, None, None]
    case = dataclasses.replace(case, ds=ds)

    # (lon, lat, z, release_step, cluster_id, group_value)
    rows = [
        # Cluster 1 (size 3, r=0, shallow cohort [0, 30)): different depths -> vertical separation
        (4.70, 4.75, 8.0, 0, 1, 1),
        (4.71, 4.78, 18.0, 0, 1, 1),
        (4.74, 4.83, 25.0, 0, 1, 1),
        # Cluster 2 (size 2, r=0, mid cohort [30, 60)): wide separation -> beyond
        (4.50, 4.60, 35.0, 0, 2, 2),
        (4.72, 4.88, 45.0, 0, 2, 2),
        # Cluster 3 (size 2, r=0): one member leaves mesh east -> OUTSIDE closure
        (5.96, 5.10, 15.0, 0, 3, 1),
        (5.10, 5.10, 15.0, 0, 3, 1),
        # Cluster 4 (size 2, r=0): depth 75 m outside cohort edges [0, 60) -> no_cohort
        (4.80, 5.10, 75.0, 0, 4, 2),
        (4.82, 5.15, 78.0, 0, 4, 2),
        # Unpaired
        (5.00, 5.00, 20.0, 0, 0, 1),
    ]
    lon_a, lat_a, z_a, rel_f, cid_f, grp_f = (np.array(c, dtype=np.float64) for c in zip(*rows))
    rel = rel_f.astype(np.int32)
    pair_ids = cid_f.astype(np.int64)
    groups = grp_f.astype(np.int32)
    init = _init_state(case.mesh, lon_a, lat_a, z_a).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
        failure_reason=np.zeros(lon_a.size, dtype=np.int8),
    )
    numerics = NumericsConfig(
        dt=RUN_DT, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, output_freq=1,
    )
    n_steps = 18
    grp_file = _write_groups(tmp / "groups_3d.nc", groups)
    section: Dict[str, Any] = {
        "pairs": {"max_cluster": 3},
        "groups": {"file": grp_file, "var": "grp"},
        "beyond_max": "count",
        "quantities": {"separation": {"quantum": 100.0, "max": 28000.0}},
        "cohorts": {
            "by": ["release_depth"],
            "release_depth": {"edges_m": [0.0, 30.0, 60.0]},
        },
        "items": [
            {
                "name": "pair_3d",
                "type": "pair_separation",
                "by": ["group", "cohort"],
                "ages_days": [2.0 / 48.0, 8.0 / 48.0, 16.0 / 48.0],
                "separation_bins_km": [0.0, 6.0, 15.0, 30.0],
                "moments": True,
                "scales_km": [2.0, 4.0, 6.0, 6.4, 10.0, 18.0],
                "tau_bins_days": [0.0, 2.0 / 48.0, 6.0 / 48.0],
                "log": True,
            },
        ],
    }
    return dict(
        case=case, init=init, numerics=numerics, n_steps=n_steps,
        direction=+1, three_d=True, rotated=False,
        section=section, pair_ids=pair_ids,
    )


def _build_rotated_3d_case(tmp: Path) -> dict:
    """3-D FESOM2 mesh in the rotated frame with analytic geographic shear.

    Pairs, bins, quantum and scales are chosen so every age separation sits well
    away from every bin edge and half-quantum (>= 1 m), and every step-end
    separation sits >= 1 m from every scale.
    """
    from kelp.readers import get_reader
    from kelp.tracking import _maybe_rotate_seeds
    from tests._fesom2_synth import write_meshdiag

    axis = synth.GRID_AXIS.copy()
    nx = axis.size
    gx, gy = np.meshgrid(axis, axis)
    lon_n = gx.ravel()
    lat_n = gy.ravel()
    tri = synth._grid_triangles(nx, nx)
    zbar = np.array([0.0, -20.0, -40.0, -60.0, -80.0, -100.0], dtype=np.float64)
    zmid = 0.5 * (np.abs(zbar[:-1]) + np.abs(zbar[1:]))
    nn = lon_n.size
    mp = write_meshdiag(
        tmp / "rot_mesh.nc", "ugrid",
        geometry=(lon_n, lat_n, tri + 1),
        zbar=zbar,
        zbar_n_bottom=np.full(nn, -100.0, dtype=np.float64),
    )

    n_time = 12
    dt = 3600.0
    times = np.arange(n_time, dtype=np.float64) * dt
    nz = zbar.size
    nz1 = zmid.size
    u_geo = 0.20 + 0.90 * (lon_n[None, None, :] - 5.0) + 1.50 * (lat_n[None, None, :] - 5.0)
    v_geo = 0.10 + 0.40 * (lon_n[None, None, :] - 5.0) + 0.80 * (lat_n[None, None, :] - 5.0)
    w_t = 2.0e-3 * np.cos(2.0 * np.pi * times / (8.0 * 3600.0))

    dp = tmp / "rot_data.nc"
    xr.Dataset(
        {
            "unod": (("time", "nz1", "nod2"), np.broadcast_to(u_geo, (n_time, nz1, nn)).copy()),
            "vnod": (("time", "nz1", "nod2"), np.broadcast_to(v_geo, (n_time, nz1, nn)).copy()),
            "w": (("time", "nz", "nod2"), np.broadcast_to(w_t[:, None, None], (n_time, nz, nn)).copy()),
            "ssh": (("time", "nod2"), np.zeros((n_time, nn), dtype=np.float64)),
        },
        coords={"time": ("time", times, {
            "units": "seconds since 2001-01-31 00:00:00",
            "calendar": "proleptic_gregorian",
        })},
    ).to_netcdf(dp)

    reader = get_reader("fesom2")
    mesh = reader.load_mesh(MeshConfig(type="fesom2", meshpath=str(mp), rotation="fesom2"))
    ds = reader.open_dataset(str(dp))
    mode = ModeConfig(Fdrift2D=False, Fdrift3D=True, var_u="unod", var_v="vnod",
                      var_w="w", var_eta="ssh")
    case = synth.Case(mesh=mesh, ds=ds, reader=reader, mode=mode,
                      file_times=times, file_dt=dt)

    # (lon, lat, z, cluster_id)
    rows = [
        # Cluster 1 (size 2): separates steadily across multiple scales
        (4.55, 4.65, 25.0, 1),
        (4.61, 4.74, 35.0, 1),
        # Cluster 2 (size 3): 3 pairs spanning different scales
        (4.80, 4.90, 20.0, 2),
        (4.85, 4.99, 40.0, 2),
        (4.93, 5.12, 55.0, 2),
    ]
    lon_a, lat_a, z_a, cid_f = (np.array(c, dtype=np.float64) for c in zip(*rows))
    pair_ids = cid_f.astype(np.int64)
    init = make_state(lon_a, lat_a, z_a).replace(
        release_step=np.zeros(lon_a.size, dtype=np.int32),
        status=np.full(lon_a.size, ALIVE, dtype=np.int32),
        failure_reason=np.zeros(lon_a.size, dtype=np.int8),
    )
    init = _maybe_rotate_seeds(init, mesh)
    numerics = NumericsConfig(
        dt=dt, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, output_freq=1,
    )
    n_steps = 8
    section: Dict[str, Any] = {
        "pairs": {"max_cluster": 3},
        "quantities": {"separation": {"quantum": 100.0, "max": 2.1e7}},
        "items": [
            {
                "name": "pair_rot",
                "type": "pair_separation",
                "ages_days": [2.0 / 24.0, 5.0 / 24.0, 8.0 / 24.0],
                "separation_bins_km": [0.0, 12.0, 24.0, 42.0],
                "moments": True,
                "scales_km": [8.0, 13.5, 19.3, 26.5, 35.0, 45.0],
                "tau_bins_days": [0.0, 2.5 / 24.0, 6.0 / 24.0],
                "log": True,
            },
        ],
    }
    return dict(
        case=case, init=init, numerics=numerics, n_steps=n_steps,
        direction=+1, three_d=True, rotated=True,
        section=section, pair_ids=pair_ids,
    )


def _build_dim3_bwd_beaching_case(tmp: Path) -> dict:
    from tests._gen_golden_3d import RUN_DT, _init_state

    def depth(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d

    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0] * 4
    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth,
                         calendar="proleptic_gregorian", node_velocity=True)
    ds = case.ds.copy(deep=True)
    lon = np.asarray(case.mesh.nodes_lon, dtype=np.float64)
    lat = np.asarray(case.mesh.nodes_lat, dtype=np.float64)
    sig = np.asarray(case.mesh.sigma, dtype=np.float64)
    zmid = 0.5 * (sig[:-1] + sig[1:])
    n_time = int(ds.sizes["time"])
    # Backward flow moves particles west (-u); negative shear in lon/lat makes pairs separate.
    u_3d = 0.25 - 0.80 * (lon[None, None, :] - 5.0) - 1.40 * (lat[None, None, :] - 5.0)
    v_3d = 0.02 - 0.40 * (lon[None, None, :] - 5.0) - 0.80 * (lat[None, None, :] - 5.0)
    ds["unod"] = (("time", "nz1", "nod2"), np.broadcast_to(u_3d, (n_time, zmid.size, lon.size)).copy())
    ds["vnod"] = (("time", "nz1", "nod2"), np.broadcast_to(v_3d, (n_time, zmid.size, lon.size)).copy())
    case = dataclasses.replace(case, ds=ds)

    # (lon, lat, z, release_step, cluster_id)
    rows = [
        # Cluster 1 (r=0): hits shallow dry strip -> beaches (cause 0) then resuspends (closure permanent!)
        (5.53, 4.75, 0.2, 0, 1),
        (5.48, 4.95, 0.3, 0, 1),
        # Cluster 2 (r=2): delayed release onto shallow strip -> beaches
        (5.55, 5.15, 0.2, 2, 2),
        (5.45, 5.25, 0.4, 2, 2),
        # Cluster 3 (r=0): exits west in its first step -> OUTSIDE closure at r + 1
        (4.002, 4.70, 15.0, 0, 3),
        (4.80, 4.70, 15.0, 0, 3),
        # Cluster 4 (r=0): exits west after a few steps -> OUTSIDE closure after passages
        (4.08, 4.90, 15.0, 0, 4),
        (4.30, 5.05, 18.0, 0, 4),
        # Cluster 5 (r=0): stays ALIVE and separates across multiple scales
        (5.25, 4.70, 20.0, 0, 5),
        (5.28, 4.75, 22.0, 0, 5),
        (5.33, 4.82, 24.0, 0, 5),
        # Cluster 6 (r=4): delayed release, stays ALIVE
        (5.20, 5.05, 15.0, 4, 6),
        (5.24, 5.12, 18.0, 4, 6),
        # Cluster 7 (r=0): depth 75 m outside cohort edges [0, 60) -> no_cohort
        (5.15, 4.85, 75.0, 0, 7),
        (5.18, 4.92, 78.0, 0, 7),
        # Cluster 8 (r=26): never released within 24 steps -> started=0
        (5.10, 5.00, 20.0, 26, 8),
        (5.12, 5.05, 20.0, 26, 8),
    ]
    lon_a, lat_a, z_a, rel_f, cid_f = (np.array(c, dtype=np.float64) for c in zip(*rows))
    rel = rel_f.astype(np.int32)
    pair_ids = cid_f.astype(np.int64)
    init = _init_state(case.mesh, lon_a, lat_a, z_a).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
        failure_reason=np.zeros(lon_a.size, dtype=np.int8),
    )
    beach = BeachingConfig(
        enabled=True, criteria=["depth"], depth_min=0.3, use_eta=True,
        resuspension="auto", min_wet_steps=1,
    )
    numerics = NumericsConfig(
        dt=RUN_DT, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, beaching=beach, output_freq=1,
    )
    n_steps = 24
    section: Dict[str, Any] = {
        "pairs": {"max_cluster": 3},
        "cohorts": {
            "by": ["release_time", "release_depth"],
            "release_depth": {"edges_m": [0.0, 30.0, 60.0]},
        },
        "items": [
            {
                "name": "pair_beach",
                "type": "pair_separation",
                "by": ["cohort"],
                "ages_days": [2.0 / 48.0, 8.0 / 48.0, 18.0 / 48.0],
                "separation_bins_km": [0.0, 8.0, 20.0, 40.0],
                "moments": True,
                "scales_km": [4.0, 7.0, 10.0, 10.5, 16.0, 28.0],
                "tau_bins_days": [0.0, 4.0 / 48.0, 10.0 / 48.0],
                "log": True,
            },
        ],
    }
    return dict(
        case=case, init=init, numerics=numerics, n_steps=n_steps,
        direction=-1, three_d=True, rotated=False,
        section=section, pair_ids=pair_ids,
    )


def _build_case(tmp: Path, spec: dict) -> dict:
    if spec.get("rotated"):
        return _build_rotated_3d_case(tmp)
    if spec["dim"] == 2:
        return _build_dim2_case(tmp, int(spec["direction"]))
    if spec.get("beaching"):
        return _build_dim3_bwd_beaching_case(tmp)
    return _build_dim3_fwd_case(tmp)


# ---------------------------------------------------------------------------
# Runner & rotated-case margin assertions
# ---------------------------------------------------------------------------

def _run_case(cfg: dict, tmp: Path, *, name: str = "run", output_freq: int = 1) -> dict:
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter, load_trajectories

    traj = tmp / f"{name}.nc"
    store = tmp / f"{name}_stats.zarr"
    case = cfg["case"]
    numerics = dataclasses.replace(cfg["numerics"], output_freq=output_freq)
    direction = int(cfg["direction"])
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start_time_idx = 0 if direction > 0 else n_time - 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stats = synth.stats_for(
            cfg["section"], case, tmp,
            n_particles=cfg["init"].n_particles,
            planned_steps=cfg["n_steps"],
            numerics=numerics,
            output_path=str(store),
            particle_pairs=cfg["pair_ids"],
        )
    stats.preflight(
        state=cfg["init"], mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=start_time_idx,
        file_times=case.file_times, n_time_total=n_time, on_exhausted="stop",
        temporal_interp=True, dt=float(numerics.dt), direction=direction,
        start_step_i=0, n_steps=cfg["n_steps"], particle_offset=0, realization_id=0,
    )
    writer = TrajectoryWriter(str(traj), cfg["init"].n_particles)
    writer.open()
    try:
        run_single_realization(
            case.mesh, case.ds, case.reader, cfg["init"], mode, numerics,
            writer=writer, start_time_idx=start_time_idx, n_steps=cfg["n_steps"],
            n_time_total=n_time, verbose=False, checkpoint_freq=0,
            temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
            sim_time_start=None, start_step_i=0, particle_offset=0,
            realization_id=0, stats=stats,
        )
    finally:
        writer.close()

    view = _store_view(store)
    attrs = view["gen"]["root_attrs"]
    out: Dict[str, Any] = dict(traj=traj, store=store, view=view, attrs=attrs)
    if output_freq == 1:
        traj_data = load_trajectories(str(traj))
        steps = O.steps_from_records(
            traj_data,
            t_g0=float.fromhex(attrs["t_g0_hex"]),
            dt=float(attrs["dt"]),
            direction=int(attrs["direction"]),
        )
        orc = O.oracle(
            cfg["section"], steps,
            clock_attrs=attrs,
            planned_steps=cfg["n_steps"],
            particle_offset=0,
            three_d=cfg["three_d"],
            reason=steps.get("reason1"),
            pair_ids=cfg["pair_ids"],
        )
        out["steps"] = steps
        out["oracle"] = orc
    return out


def _dist_to_half_quantum(x: float, quantum: float) -> float:
    """Distance in metres from ``x`` to the nearest half-quantum ``(k + 0.5) * q``."""
    u = x / quantum
    nearest_half = math.floor(u) + 0.5
    return abs(u - nearest_half) * quantum


def _assert_rotated_design_margins(cfg: dict, res: dict) -> None:
    """Assert that every age separation is >= 1 m from every bin edge and half-quantum
    (for ``d``, ``dx``, ``dy``), and every step-end separation is >= 1 m from every scale."""
    steps = res["steps"]
    attrs = res["attrs"]
    dt = float(attrs["dt"])
    n_steps, n_part = steps["status1"].shape
    pairs = O._pair_list_from_ids(cfg["pair_ids"], n_part=n_part, n_pulses=1)
    assert len(pairs) > 0

    it = cfg["section"]["items"][0]
    ages_steps = [int(round(float(a) * 86400.0 / dt)) for a in it["ages_days"]]
    sep_edges_m = np.asarray(it["separation_bins_km"], dtype=np.float64) * 1000.0
    scales_m = np.asarray(it["scales_km"], dtype=np.float64) * 1000.0
    tau_edges_s = np.asarray(it["tau_bins_days"], dtype=np.float64) * 86400.0
    q_sep = float(cfg["section"]["quantities"]["separation"]["quantum"])
    r_all = np.maximum(steps["release_step"], 0)

    checked_ages = 0
    checked_steps = 0
    for a, b in pairs:
        r = int(r_all[a])
        d_rel = O._pair_separation(
            float(steps["lon0"][r, a]), float(steps["lat0"][r, a]),
            float(steps["lon0"][r, b]), float(steps["lat0"][r, b]),
        )
        min_rel = float(np.min(np.abs(scales_m - d_rel)))
        assert min_rel >= 1.0, f"release separation {d_rel} within 1 m of a scale ({min_rel} m)"

        passages: List[Tuple[int, int, float]] = []
        k0 = int(np.sum(scales_m <= d_rel))
        span_d: List[Tuple[int, float, float]] = []
        for g in range(r, n_steps):
            if not (int(steps["status0"][g, a]) == ALIVE and int(steps["status0"][g, b]) == ALIVE
                    and int(steps["status1"][g, a]) == ALIVE and int(steps["status1"][g, b]) == ALIVE):
                break
            d0 = O._pair_separation(
                float(steps["lon0"][g, a]), float(steps["lat0"][g, a]),
                float(steps["lon0"][g, b]), float(steps["lat0"][g, b]),
            )
            d1 = O._pair_separation(
                float(steps["lon1"][g, a]), float(steps["lat1"][g, a]),
                float(steps["lon1"][g, b]), float(steps["lat1"][g, b]),
            )
            min_sc = float(np.min(np.abs(scales_m - d1)))
            assert min_sc >= 1.0, f"step {g} pair ({a}, {b}) d1={d1} within 1 m of scale ({min_sc} m)"
            checked_steps += 1
            span_d.append((g, d0, d1))

            if (g + 1 - r) in ages_steps:
                min_edge = float(np.min(np.abs(sep_edges_m - d1)))
                assert min_edge >= 1.0, f"age step {g} pair ({a}, {b}) d1={d1} within 1 m of bin edge ({min_edge} m)"
                dx, dy = O._pair_components(
                    float(steps["lon1"][g, a]), float(steps["lat1"][g, a]),
                    float(steps["lon1"][g, b]), float(steps["lat1"][g, b]),
                )
                for label, val in (("d", d1), ("dx", dx), ("dy", dy)):
                    dh = _dist_to_half_quantum(val, q_sep)
                    assert dh >= 1.0, f"age step {g} pair ({a}, {b}) {label}={val} within 1 m of half quantum ({dh} m)"
                checked_ages += 1

        for sc in range(k0, scales_m.size):
            sm = float(scales_m[sc])
            for g, d0, d1 in span_d:
                if d1 >= sm:
                    frac = 0.0 if d0 >= sm else (sm - d0) / (d1 - d0)
                    passages.append((sc, g, frac))
                    break
            else:
                break
        for idx in range(1, len(passages)):
            _, g0, f0 = passages[idx - 1]
            _, g1, f1 = passages[idx]
            tau = (float(g1 - g0) + (f1 - f0)) * dt
            assert _dist_to_half_quantum(tau, 1.0) >= 1e-2, f"tau={tau} too close to half-second"
            assert float(np.min(np.abs(tau_edges_s - tau))) >= 1e-2, f"tau={tau} too close to tau bin edge"

    assert checked_ages > 0 and checked_steps > 0


# ---------------------------------------------------------------------------
# Parametrised oracle tests
# ---------------------------------------------------------------------------

CASES = [
    pytest.param(dict(dim=2, direction=+1), id="dim2_fwd"),
    pytest.param(dict(dim=2, direction=-1), id="dim2_bwd"),
    pytest.param(dict(dim=3, direction=+1), id="dim3_fwd"),
    pytest.param(dict(dim=3, direction=+1, rotated=True), id="dim3_fwd_rotated"),
    pytest.param(dict(dim=3, direction=-1, delayed=True, beaching=True),
                 id="dim3_bwd_delayed_beaching"),
]


@pytest.mark.parametrize("case", CASES)
def test_store_equals_the_oracle(case, tmp_path):
    """Store dense arrays, coordinates, pair tables and canonical rows equal the
    every-step oracle (bitwise unrotated; exact integers and 1e-6 fractions rotated)."""
    cfg = _build_case(tmp_path, case)
    try:
        res = _run_case(cfg, tmp_path)
    finally:
        if case.get("rotated"):
            cfg["case"].ds.close()

    if case.get("rotated"):
        _assert_rotated_design_margins(cfg, res)

    assert_store_equals_oracle(res["view"], res["oracle"], rotated=bool(case.get("rotated")))

    # Non-vacuity preconditions per case
    gen = res["view"]["gen"]
    rows = res["view"]["rows"]
    if case.get("rotated"):
        d = gen["dense"]["pair_rot"]
        assert int(d["hist"][0].sum()) > 0
        assert int(d["n"][0].sum()) > 0
        assert int(d["reached"][0].sum()) > 0
        assert int(d["completed"][0].sum()) > 0
        assert int(d["hist_tau"][0].sum()) > 0
        assert rows["pair_rot"]["g"].size > 0
    elif case["dim"] == 2:
        d = gen["dense"]["pair_full"]
        tab = gen["tables"]["pair_full"]
        assert int(d["hist"][0].sum()) > 0
        assert int(d["hist_outside"][0].sum()) > 0
        assert int(d["n"][0].sum()) > 0
        assert int(d["beyond"][0].sum()) > 0
        assert int(d["closed"][0][:, 1].sum()) > 0
        assert int(d["no_cohort"][0].sum()) > 0
        assert int(d["no_cohort_reached"][0].sum()) > 0
        assert int(d["reached"][0].sum()) > 0
        assert int(d["completed"][0].sum()) > 0
        assert int(d["hist_tau"][0].sum()) > 0
        assert int(d["tau_outside"][0].sum()) > 0
        assert rows["pair_full"]["g"].size > 0
        assert int(rows["pair_full"]["ordinal"].max()) >= 1
        assert np.any(rows["pair_full"]["tau_valid"] == 0)
        assert np.any(rows["pair_full"]["tau_valid"] == 1)
        assert np.any(tab["started"][0] == 0)
        assert np.any(tab["cause"][0] == 1)
    elif case.get("beaching"):
        d = gen["dense"]["pair_beach"]
        tab = gen["tables"]["pair_beach"]
        steps = res["steps"]
        assert int(d["hist"][0].sum()) > 0
        assert int(d["n"][0].sum()) > 0
        assert int(d["closed"][0][:, 0].sum()) > 0, "expected beached pair closures"
        assert int(d["closed"][0][:, 1].sum()) > 0, "expected outside pair closures"
        assert int(d["no_cohort"][0].sum()) > 0
        assert int(d["reached"][0].sum()) > 0
        assert int(d["completed"][0].sum()) > 0
        assert rows["pair_beach"]["g"].size > 0
        assert np.any(tab["started"][0] == 0)
        assert np.any(tab["closed_n"][0] == 1), "expected pair closed in its first step"
        # Confirm at least one beached particle resuspended while its pair stayed closed
        resusp = (steps["status0"] == BEACHED) & (steps["status1"] == ALIVE)
        assert resusp.any(), "expected beaching followed by resuspension"
    else:
        # 3-D forward unrotated
        d = gen["dense"]["pair_3d"]
        assert int(d["hist"][0].sum()) > 0
        assert int(d["n"][0].sum()) > 0
        assert int(d["beyond"][0].sum()) > 0
        assert int(d["closed"][0][:, 1].sum()) > 0
        assert int(d["no_cohort"][0].sum()) > 0
        assert int(d["reached"][0].sum()) > 0
        assert int(d["completed"][0].sum()) > 0
        assert rows["pair_3d"]["g"].size > 0


# ---------------------------------------------------------------------------
# Oracle discrimination and output_freq invariance
# ---------------------------------------------------------------------------

def test_oracle_rejects_a_wrong_store(tmp_path):
    """Altering one dense count or one pair table value turns the comparison red
    and names the altered array."""
    import zarr

    cfg = _build_dim2_case(tmp_path, direction=+1)
    res = _run_case(cfg, tmp_path)
    assert_store_equals_oracle(res["view"], res["oracle"])

    # 1. Alter one dense count
    bad_dense = tmp_path / "wrong_dense_stats.zarr"
    shutil.copytree(res["store"], bad_dense)
    root = zarr.open_group(str(bad_dense), mode="r+")
    arr = root["gen_000001/dense/pair_full/reached"]
    data = np.asarray(arr[...])
    flat = data.ravel()
    nz = np.flatnonzero(flat > 0)
    assert nz.size > 0
    flat[nz[0]] += 1
    arr[...] = flat.reshape(data.shape)

    bad_dense_view = _store_view(bad_dense, verify=False)
    with pytest.raises(AssertionError, match=r"pair_full\.reached"):
        assert_store_equals_oracle(bad_dense_view, res["oracle"])

    # 2. Alter one pair table value
    bad_table = tmp_path / "wrong_table_stats.zarr"
    shutil.copytree(res["store"], bad_table)
    root2 = zarr.open_group(str(bad_table), mode="r+")
    t_arr = root2["gen_000001/tables/pair_full/closed_n"]
    tdata = np.asarray(t_arr[...]).copy()
    tdata[0] += 1
    t_arr[...] = tdata

    bad_table_view = _store_view(bad_table, verify=False)
    with pytest.raises(AssertionError, match=r"tables pair_full\.closed_n"):
        assert_store_equals_oracle(bad_table_view, res["oracle"])


def test_same_store_at_output_freq_24(tmp_path):
    """The 2-D forward case produces the identical store at output_freq 1 and 24."""
    cfg = _build_dim2_case(tmp_path, direction=+1)
    res_1 = _run_case(cfg, tmp_path, name="freq1", output_freq=1)
    res_24 = _run_case(cfg, tmp_path, name="freq24", output_freq=24)
    _assert_stores_identical(res_24["view"], res_1["view"])
