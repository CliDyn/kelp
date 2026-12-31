"""Every-step oracle checks for sums, field_events and crossing row properties.

Each case runs the tracker once at ``output_freq: 1`` with a statistics set
that exercises ``sums`` (fixed-point sums, products, eddy velocities against a
reference, weighted twins, ``every_steps``, ``min_follow_up_days``, two-layer
labels, ``invalid`` / ``beyond`` / ``outside``), ``crossings`` and
``horizon_crossings`` with ``log_properties``, and ``field_events`` (shared
evenly-spaced level sets, all hold kinds and candidates, ``T = 0`` and
``T > 0``, ``from_start``, ``failed``, ``unresolved`` by gap / beached /
outside, end-of-run ``pending`` records, ``holds`` / ``values`` / ``status``
streams with hash sampling, weighted twins, multi-entry fields and
``label_per_entry``).

Four more cases run the 3-D node case (potential temperature in kelvin, a
derived sigma2) with a maximum particle age: ``field_events`` with the three
instants of a hold row, the pending table, change sums and a home hold beside
its side twin, on the general path and with 2500 particles on the fast
kernels; ``sums`` of ``delta_<name>`` quantities; and ``field_excursions``.

The oracle in ``tests/_stats_oracle.py`` recomputes every dense array,
coordinate, table and row stream from the trajectory records, the field and
reference files and the sampler's dump alone, with plain loops and an
interval-by-interval hold rule.  Unrotated runs must match bit for bit; the
rotated 3-D run is constructed away from every bin edge and level-set value
and matches exactly on integers, steps and ordinals and within tight
tolerances on fractions, positions and properties.
"""
from __future__ import annotations

import copy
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
from tests._bitwise import assert_bitwise

# Long pure-Python every-step oracles (one case runs 2048 particles): the CI runs
# this file in its own job, where no other test process competes for the cores.
pytestmark = pytest.mark.heavy

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

#: Rotated 3-D case: constant geographic velocities (m/s) and linear scalar
#: coefficients ``a0 + a_lon*(lon - 5) + a_lat*(lat - 5) + a_z*z + a_t*t``.
ROT_U = 1.0
ROT_V = 0.25
ROT_W_AMP = 3.0e-3
ROT_W_PERIOD_S = 8.0 * 3600.0
ROT_THETAO = (10.0, 0.4, 0.5, -0.01, 5.0e-5)
ROT_SO = (35.0, 0.1, -0.05, 0.0, 2.0e-5)


# ---------------------------------------------------------------------------
# Synthetic files (fields, references, labels)
# ---------------------------------------------------------------------------

def _write_two_entry_field(path: Path, x0: float, x1: float, *,
                           step: float = 0.25, with_gap: bool = True,
                           smooth_linear: bool = False) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray]:
    """A 2-entry lon-lat field ``(field, lat, lon)`` on ``[x0, x1]``."""
    n = int(round((x1 - x0) / step))
    lon_c = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    lat_c = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    gx, gy = np.meshgrid(lon_c, lat_c)
    mid = 0.5 * (x0 + x1)
    if smooth_linear:
        f0 = 3.0 * (gx - 4.21) + 0.05 * (gy - mid)
        f1 = -2.6 * (gx - 4.21) + 0.05 * (gy - mid)
    else:
        period = 0.16
        f0 = 0.25 * np.sin(2.0 * np.pi * (gx - x0) / period) + 0.06 * (gy - mid)
        f1 = 0.22 * np.cos(2.0 * np.pi * (gx - x0) / period) - 0.05 * (gy - mid)
    if with_gap:
        # Place a small NaN patch near the centre so particles with pending holds hit a gap.
        mid_j = n // 2
        mid_i = n // 2
        f0[mid_j - 1:mid_j + 2, mid_i - 1:mid_i + 2] = np.nan
    data = np.stack([f0, f1], axis=0).astype(np.float64)
    xr.Dataset(
        {"val": (("field", "lat", "lon"), data)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(path)
    return str(path), lon_c, lat_c, data


def _write_reference(path: Path, x0: float, x1: float, *,
                     step: float = 0.5, n_layers: Optional[int] = None,
                     with_nan_cell: bool = True) -> str:
    """Mean-velocity reference on ``[x0, x1]``; ``u_ref = 0.2495`` tests
    half-to-even rounding (``249.5 -> 250`` at quantum ``1e-3``)."""
    n = int(round((x1 - x0) / step))
    lon_c = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    lat_c = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    if n_layers is None:
        u = np.full((n, n), 0.2495, dtype=np.float64)
        v = np.full((n, n), 0.0205, dtype=np.float64)
        if with_nan_cell:
            # One NaN cell inside the west half (triggers invalid in sums_cell)
            # and one in the east half.
            u[0, 0] = np.nan
            v[0, 0] = np.nan
            u[0, -1] = np.nan
            v[0, -1] = np.nan
        dims = ("lat", "lon")
    else:
        u = np.full((n_layers, n, n), 0.2495, dtype=np.float64)
        v = np.full((n_layers, n, n), 0.0205, dtype=np.float64)
        for k in range(n_layers):
            u[k] += 0.005 * k
            v[k] -= 0.002 * k
        if with_nan_cell:
            u[:, 0, 0] = np.nan
            v[:, 0, 0] = np.nan
            u[:, 0, -1] = np.nan
            v[:, 0, -1] = np.nan
        dims = ("layer", "lat", "lon")
    xr.Dataset(
        {"u_ref": (dims, u), "v_ref": (dims, v)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(path)
    return str(path)


def _write_two_layer_labels(path: Path, x0: float, x1: float, *,
                            step: float = 0.5) -> str:
    """Two label layers on ``[x0, x1]``: layer 0 splits west/east (0/1),
    layer 1 marks south (0) and leaves north unlabelled (-1)."""
    n = int(round((x1 - x0) / step))
    centres = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    lon, lat = np.meshgrid(centres, centres)
    mid = 0.5 * (x0 + x1)
    layer0 = np.where(lon < mid, 0, 1)
    layer1 = np.where(lat < mid, 0, -1)
    xr.Dataset(
        {"label": (("layer", "lat", "lon"), np.stack([layer0, layer1]).astype(np.int32))},
        coords={"lon": centres, "lat": centres},
    ).to_netcdf(path)
    return str(path)


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _weights(n: int) -> np.ndarray:
    """Signed weights with a zero weight and a half-quantum tie at quantum 0.25."""
    q = 0.25
    k = ((5 * np.arange(n)) % 11 - 3).astype(np.float64)
    w = q * k - 0.25 * q * np.sign(k)
    if n > 1:
        w[1] = q * k[1] + 0.5 * q
    return w


def _build_section(tmp: Path, *, three_d: bool, x0: float, x1: float,
                   direction: int = 1, with_cohorts: bool = False,
                   rotated: bool = False) -> dict:
    mid = 0.5 * (x0 + x1)
    depth_edges = [0.0, 20.0, 45.0, 80.0]
    field_step = 0.5 if rotated else 0.05
    fx0, fx1 = (x0, x1) if rotated else (x0 - 0.1, x1 + 0.1)
    field_path, _fl, _fa, _fd = _write_two_entry_field(
        tmp / "field.nc", fx0, fx1, step=field_step,
        with_gap=not rotated, smooth_linear=rotated)
    ref_path = _write_reference(
        tmp / "ref.nc", x0, x1, step=0.5,
        n_layers=(len(depth_edges) - 1) if three_d else None,
        with_nan_cell=not rotated)
    lab_path = _write_two_layer_labels(tmp / "labels.nc", x0, x1, step=0.5)

    # Shift grid/line edges in the rotated case so every step end is well away from edges.
    if rotated:
        west_grid = {"lonlat": {"lon": [3.0, 5.4, 0.8], "lat": [3.0, 7.0, 0.8]}}
        line_coords = [
            {"name": "m1", "coords": [[4.170, 3.50], [4.170, 6.50]]},
            {"name": "m2", "coords": [[4.236, 6.50], [4.236, 3.50]]},
        ]
        fe_levels = [-0.20, -0.10, 0.0, 0.10]
        fe_holds = [
            {"offset": 0.05, "days": 0.08333333333333333, "hold": "side", "candidate": "first", "log": True},
            {"offset": 0.05, "days": 0.25, "hold": "offset", "candidate": "any", "log": True},
            {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
        ]
        u_max = 2.0
    else:
        west_step = 0.25 if not three_d else 0.2
        west_grid = {"lonlat": {"lon": [x0, mid, west_step], "lat": [x0, x1, west_step]}}
        line_coords = [
            {"name": "m_w", "coords": [[mid - 0.15, x0 + 0.1], [mid - 0.15, x1 - 0.1]]},
            {"name": "m_e", "coords": [[mid + 0.15, x1 - 0.1], [mid + 0.15, x0 + 0.1]]},
        ]
        if three_d:
            line_coords[0]["depth_range"] = [0.0, 55.0]
        fe_levels = [-0.10, 0.0, 0.10]
        fe_holds = [
            {"offset": 0.05, "days": 0.0625 if three_d else 0.125,
             "hold": "side", "candidate": "first", "log": True},
            {"offset": 0.10, "days": 0.0625 if three_d else 0.125,
             "hold": "offset", "candidate": "first", "log": True},
            {"offset": 0.05, "days": 0.125 if three_d else 0.25,
             "hold": "offset", "candidate": "any", "log": True},
            {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
            {"offset": 0.05, "days": 0.0, "hold": "side", "candidate": "first", "log": False},
        ]
        # Tight u.max triggers beyond_max: count on part of the domain while
        # keeping valid samples in n > 0 (backward runs start at larger t).
        u_max = 0.315 if direction > 0 else 0.365

    sec: Dict[str, Any] = {
        "variables": ["thetao", "so"],
        "quantities": {
            "u": {"quantum": 1e-3, "max": u_max},
            "v": {"quantum": 1e-3, "max": 1.0},
            "thetao": {"quantum": 0.01, "max": 50.0},
            "so": {"quantum": 0.01, "max": 50.0},
        },
        "beyond_max": "count",
        "weights": {"quantum": 0.25},
        "grids": {
            "west": west_grid,
            "lab": {"lonlat": {"lon": [x0, x1, 0.5], "lat": [x0, x1, 0.5]}},
            "fgrid": {"lonlat": {"lon": [fx0, fx1, field_step], "lat": [fx0, fx1, field_step]}},
        },
        "labels": {
            "layered": {"grid": "lab", "var": "label", "file": lab_path},
        },
        "fields": {
            "f2": {"grid": "fgrid", "file": field_path, "var": "val"},
        },
        "references": {
            "eul_mean": {"grid": "lab", "file": ref_path, "u": "u_ref", "v": "v_ref"},
        },
        "windows": {"d": {"every": "1D"}},
        "age_bins": {"a": {"every_days": 0.25, "max_days": 1.0}},
        "items": [],
    }
    if three_d:
        sec["depth_bins"] = {"layers": depth_edges}
        sec["references"]["eul_mean"]["depth_bins"] = "layers"
        sec["labels"]["sectors"] = {
            "grid": "lab",
            "boxes": {
                "south": [x0 + 0.1, x1 - 0.1, x0 + 0.1, mid],
                "north": [x0 + 0.1, x1 - 0.1, mid, x1 - 0.1],
            },
        }
    if with_cohorts:
        sec["cohorts"] = (
            {"by": ["release_time", "release_depth"],
             "release_depth": {"edges_m": [0.0, 35.0, 70.0]}}
            if three_d else {"by": ["release_time"]}
        )

    depth_by = ["depth"] if three_d else []
    coh_by = ["cohort"] if with_cohorts else []
    props_cross = ["thetao", "u", "v"] + (["w"] if three_d else [])
    props_fe = ["thetao", "u"] + (["w"] if three_d else [])
    sums_quants = ["u", "v", "u_eddy", "v_eddy", "thetao", "age"] + (["w", "z"] if three_d else [])
    sums_prods = [["u_eddy", "u_eddy"], ["v_eddy", "v_eddy"], ["u_eddy", "v_eddy"], ["u", "thetao"]]
    if three_d:
        sums_prods.append(["w", "thetao"])

    sec["items"].extend([
        {
            "name": "sec_props",
            "type": "crossings",
            "window": "d",
            "age_bins": "a",
            "by": ["line", "direction"] + depth_by + ["window"] + coh_by + ["age"],
            "per_particle": True,
            "log": True,
            "log_properties": props_cross,
            "weighted": True,
            "max_piece_km": 1000.0,
            "lines": {"inline": line_coords},
        },
        {
            "name": "sums_cell",
            "type": "sums",
            "grid": "west",
            "window": "d",
            "by": ["cell"] + depth_by + ["window"] + coh_by,
            "quantities": sums_quants,
            "products": sums_prods,
            "reference": "eul_mean",
            "weighted": True,
            "every_steps": 2,
            "min_follow_up_days": 0.04,
        },
        {
            "name": "sums_lab",
            "type": "sums",
            "labels": "layered",
            "by": ["label"],
            "quantities": ["u_eddy", "so"],
            "products": [["u_eddy", "so"]],
            "reference": "eul_mean",
        },
        {
            "name": "fe_holds",
            "type": "field_events",
            "field": "f2",
            "levels": fe_levels,
            "holds": fe_holds,
            "window": "d",
            "age_bins": "a",
            "by": ["hold", "field", "level", "direction"] + depth_by + ["window"] + coh_by + ["age"],
            "log": True,
            "log_properties": props_fe,
            "pending_capacity": 16.0,
            "stream": {"sample": 0.75, "seed": 17},
            "weighted": True,
        },
        {
            "name": "fe_lpe",
            "type": "field_events",
            "field": "f2",
            "levels": [0.0],
            "holds": [{"offset": 0.05, "days": 0.0625 if three_d else 0.125}],
            "labels": "layered",
            "label_per_entry": True,
            "by": ["hold", "field", "label"],
            "log": False,
            "pending_capacity": 16.0,
            "stream": True,
        },
    ])
    if three_d:
        sec["items"].append({
            "name": "h35",
            "type": "horizon_crossings",
            "depth": 35.0,
            "area": {"labels": "sectors"},
            "window": "d",
            "by": ["label", "direction", "window"],
            "log": True,
            "log_properties": ["thetao", "w", "u"],
            "weighted": True,
        })
        for it in sec["items"]:
            if "depth" in it.get("by", []):
                it["depth_bins"] = "layers"
    return sec


def _build_rotated_3d_case(tmp: Path) -> Tuple[synth.Case, Any, NumericsConfig, int]:
    """3-D FESOM2 node case loaded with ``rotation='fesom2'`` and analytic
    geographic fields."""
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

    n_time = 14
    dt = 3600.0
    times = np.arange(n_time, dtype=np.float64) * dt
    nz = zbar.size
    nz1 = zmid.size
    w_t = ROT_W_AMP * np.cos(2.0 * np.pi * times / ROT_W_PERIOD_S)
    a0, alon, alat, az, at = ROT_THETAO
    s0, slon, slat, sz, st = ROT_SO
    thetao = (a0 + alon * (lon_n[None, None, :] - 5.0)
              + alat * (lat_n[None, None, :] - 5.0)
              + az * zmid[None, :, None] + at * times[:, None, None])
    so = (s0 + slon * (lon_n[None, None, :] - 5.0)
          + slat * (lat_n[None, None, :] - 5.0)
          + sz * zmid[None, :, None] + st * times[:, None, None])

    dp = tmp / "rot_data.nc"
    xr.Dataset(
        {
            "unod": (("time", "nz1", "nod2"), np.full((n_time, nz1, nn), ROT_U, dtype=np.float64)),
            "vnod": (("time", "nz1", "nod2"), np.full((n_time, nz1, nn), ROT_V, dtype=np.float64)),
            "w": (("time", "nz", "nod2"), np.broadcast_to(w_t[:, None, None], (n_time, nz, nn)).copy()),
            "ssh": (("time", "nod2"), np.zeros((n_time, nn), dtype=np.float64)),
            "thetao": (("time", "nz1", "nod2"), thetao, {"units": "degC"}),
            "so": (("time", "nz1", "nod2"), so, {"units": "psu"}),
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

    seeds = [
        (4.12, 4.15, 31.0),
        (4.12, 4.70, 39.0),
        (4.12, 5.15, 29.0),
        (4.12, 5.65, 41.0),
    ]
    lon, lat, z = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    init = make_state(lon, lat, z)
    init = init.replace(
        release_step=np.zeros(lon.size, dtype=np.int32),
        status=np.full(lon.size, ALIVE, dtype=np.int32),
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    init = _maybe_rotate_seeds(init, mesh)
    numerics = NumericsConfig(
        dt=dt, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, output_freq=1,
    )
    return case, init, numerics, 5


def _build_case(tmp: Path, spec: dict) -> dict:
    dim = int(spec["dim"])
    direction = int(spec["direction"])
    rotated = bool(spec.get("rotated", False))
    delayed = bool(spec.get("delayed", False))
    beaching = bool(spec.get("beaching", False))
    three_d = dim == 3

    if rotated:
        case, init, numerics, n_steps = _build_rotated_3d_case(tmp)
        x0, x1 = 3.0, 7.0
        section = _build_section(tmp, three_d=True, x0=x0, x1=x1,
                                 direction=direction, with_cohorts=False, rotated=True)
        return dict(case=case, init=init, numerics=numerics, n_steps=n_steps,
                    direction=direction, three_d=True, rotated=True, section=section,
                    x0=x0, x1=x1)

    if not three_d:
        x0, x1 = 3.0, 7.0
        case = synth.case_2d(n_time=24, calendar="proleptic_gregorian",
                             scalars=True, node_velocity=True)
        # Put a NaN scalar at one interior node so invalid > 0 in sums.
        ds = case.ds.copy(deep=True)
        nan_node = int(np.flatnonzero(
            (case.mesh.nodes_lon == 4.0) & (case.mesh.nodes_lat == 6.0))[0])
        ds["thetao"][:, nan_node] = np.nan
        case = dataclasses.replace(case, ds=ds)
        seeds = [
            (4.55, 4.30), (4.65, 4.80), (4.85, 5.20), (4.95, 5.65),
            (5.10, 5.95), (5.20, 4.20), (5.55, 4.90), (5.65, 5.35),
            (3.25, 3.25),  # inside the west-half NaN reference cell
            (4.05, 5.95),  # near the NaN thetao node
            (6.85, 3.25),  # near the east-half NaN reference cell and east edge
            (3.15, 4.60),  # leaves west edge when backward
            (6.90, 5.40),  # leaves east edge when forward
        ]
        lon, lat = (np.array(c, dtype=np.float64) for c in zip(*seeds))
        init = make_state(lon, lat).replace(
            release_step=np.zeros(lon.size, dtype=np.int32),
            status=np.full(lon.size, ALIVE, dtype=np.int32),
            failure_reason=np.zeros(lon.size, dtype=np.int8),
        )
        numerics = NumericsConfig(
            dt=3600.0, integrator="rk2", uv_interp="barycentric",
            temporal_interp=True, output_freq=1,
        )
        n_steps = 16
        section = _build_section(tmp, three_d=False, x0=x0, x1=x1,
                                 direction=direction, with_cohorts=False, rotated=False)
        return dict(case=case, init=init, numerics=numerics, n_steps=n_steps,
                    direction=direction, three_d=False, rotated=False, section=section,
                    x0=x0, x1=x1)

    # 3-D unrotated case
    x0, x1 = 4.0, 6.0
    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0] * 3

    def depth_fn(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        if beaching:
            d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d

    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth_fn,
                         calendar="proleptic_gregorian", scalars=True, node_velocity=True)
    ds = case.ds.copy(deep=True)
    w_rec = 2.5e-3 * np.cos(2.0 * np.pi * np.arange(len(eta)) / 10.0)
    ds["w"][:] = w_rec[:, None, None]
    # Put a NaN thetao at one node to exercise invalid samples.
    nan_idx = int(np.argmin((case.mesh.nodes_lon - 4.5) ** 2 + (case.mesh.nodes_lat - 5.5) ** 2))
    ds["thetao"][:, :, nan_idx] = np.nan
    case = dataclasses.replace(case, ds=ds)

    # (lon, lat, z, release_step_if_delayed)
    seeds_3d = [
        (4.75, 4.55, 32.0, 0),
        (4.85, 4.85, 38.0, 3),
        (4.95, 5.15, 34.0, 6),
        (5.10, 5.35, 36.0, 0),
        (5.20, 4.70, 28.0, 3),
        (5.30, 5.00, 40.0, 0),
        (5.45, 4.65, 0.4, 0),   # shallow strip when beaching
        (5.45, 5.35, 0.5, 3),   # shallow strip when beaching
        (4.25, 4.25, 25.0, 0),  # inside the west-half NaN reference cell
        (4.52, 5.48, 25.0, 0),  # near NaN thetao node
        (5.75, 4.25, 20.0, 0),  # near NaN reference cell
        (5.96, 4.40, 15.0, 0),  # exits east when forward
        (4.04, 4.40, 15.0, 0),  # exits west when backward
        (5.05, 5.65, 72.0, 6),  # outside cohort depth edges
    ]
    lon, lat, z, rel_d = (np.array(c, dtype=np.float64) for c in zip(*seeds_3d))
    rel = (rel_d.astype(np.int32) if delayed else np.zeros(lon.size, dtype=np.int32))
    from tests._gen_golden_3d import _init_state
    init = _init_state(case.mesh, lon, lat, z).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    beach_cfg = (
        BeachingConfig(enabled=True, criteria=["depth", "stochastic"], depth_min=0.3,
                       use_eta=True, t_beach=7200.0, resuspension="auto_or_stochastic",
                       t_resuspend=5400.0, min_wet_steps=1, seed=4242)
        if beaching else BeachingConfig(enabled=False)
    )
    numerics = NumericsConfig(
        dt=1800.0, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, beaching=beach_cfg, output_freq=1,
    )
    n_steps = 24
    section = _build_section(tmp, three_d=True, x0=x0, x1=x1,
                             direction=direction, with_cohorts=delayed, rotated=False)
    return dict(case=case, init=init, numerics=numerics, n_steps=n_steps,
                direction=direction, three_d=True, rotated=False, section=section,
                x0=x0, x1=x1)


# ---------------------------------------------------------------------------
# Store reader & comparisons
# ---------------------------------------------------------------------------

def _store_view(path: Path, *, verify: bool = True) -> dict:
    """Latest generation, all canonical streams (unnamed and named) and tables."""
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


def _col_tol(col: str) -> Optional[float]:
    if col in ("frac", "at_frac", "first_frac", "last_frac"):
        return 1e-6
    if col in ("lon", "lat", "z", "value") or col.startswith("prop_"):
        return 1e-9
    return None


def assert_store_equals_oracle(view: dict, orc: dict, *, rotated: bool = False) -> None:
    """Compare every dense array, coordinate, table and stream of a store
    against the oracle.

    Unrotated runs compare integers and floats bit for bit.  Rotated runs
    compare integers, step indices and ordinals exactly, ``frac`` / ``at_frac``
    to ``1e-6``, and ``lon`` / ``lat`` / ``z`` / ``value`` / ``prop_*`` to
    ``1e-9``.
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
                tol = _col_tol(name)
                assert tol is not None, (item, name)
                np.testing.assert_allclose(got, want, rtol=0.0, atol=tol,
                                           equal_nan=True, err_msg=f"tables {item}.{name}")
            else:
                assert_bitwise(got, want, f"tables {item}.{name}")

    assert sorted(view["rows"]) == sorted(orc["rows"])
    for sid, cols in orc["rows"].items():
        assert list(view["rows"][sid]) == list(cols), sid
        for name, want in cols.items():
            got = view["rows"][sid][name]
            if rotated and np.asarray(want).dtype.kind == "f":
                tol = _col_tol(name)
                assert tol is not None, (sid, name)
                np.testing.assert_allclose(got, want, rtol=0.0, atol=tol,
                                           equal_nan=True, err_msg=f"rows {sid}.{name}")
            else:
                assert_bitwise(got, want, f"rows {sid}.{name}")


def _run_case(cfg: dict, tmp: Path, *, name: str = "run") -> dict:
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter, load_trajectories

    traj = tmp / f"{name}.nc"
    store = tmp / f"{name}_stats.zarr"
    dump: List[dict] = []
    weights = _weights(cfg["init"].n_particles)
    case = cfg["case"]
    numerics = cfg["numerics"]
    direction = int(cfg["direction"])
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start_time_idx = 0 if direction > 0 else n_time - 1

    stats = synth.stats_for(
        cfg["section"], case, tmp,
        n_particles=cfg["init"].n_particles,
        planned_steps=cfg["n_steps"],
        numerics=numerics,
        output_path=str(store),
        particle_weights=weights,
        sample_dump=dump,
    )
    stats.preflight(
        state=cfg["init"], mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=start_time_idx,
        file_times=case.file_times, n_time_total=n_time, on_exhausted="stop",
        temporal_interp=True, dt=float(numerics.dt), direction=direction,
        start_step_i=0, n_steps=cfg["n_steps"], particle_offset=0, realization_id=0,
    )
    read_vars = list(stats.read_vars())
    writer = TrajectoryWriter(str(traj), cfg["init"].n_particles)
    writer.open()
    try:
        run_single_realization(
            case.mesh, case.ds, case.reader, cfg["init"], mode, numerics,
            writer=writer, start_time_idx=start_time_idx, n_steps=cfg["n_steps"],
            n_time_total=n_time, verbose=False, checkpoint_freq=0,
            temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
            sim_time_start=None, start_step_i=0, particle_offset=0,
            realization_id=0, stats=stats, sample_vars=read_vars,
        )
    finally:
        writer.close()
    view = _store_view(store)
    attrs = view["gen"]["root_attrs"]
    traj_data = load_trajectories(str(traj))
    steps = O.steps_from_records(
        traj_data,
        t_g0=float.fromhex(attrs["t_g0_hex"]),
        dt=float(attrs["dt"]),
        direction=int(attrs["direction"]),
    )
    store_values = {
        it["name"]: view["gen"]["coords"][it["name"]]["value"][0]
        for it in cfg["section"]["items"]
        if it["type"] == "field_events"
    }
    orc = O.oracle(
        cfg["section"], steps,
        clock_attrs=attrs,
        planned_steps=cfg["n_steps"],
        particle_offset=0,
        three_d=cfg["three_d"],
        reason=steps.get("reason1"),
        particle_weights=weights,
        samples=dump,
        store_values=store_values,
    )
    return dict(traj=traj, store=store, dump=dump, weights=weights,
                view=view, steps=steps, oracle=orc, attrs=attrs)


def _assert_rotated_design_margins(cfg: dict, res: dict) -> None:
    """Assert that every step end of the rotated case lies at least 1e-2 deg
    from every bin edge and crossing line, and at least 1e-6 field units from
    every level-set value."""
    sec = cfg["section"]
    steps = res["steps"]
    alive = steps["status1"] == ALIVE
    lon1 = steps["lon1"][alive]
    lat1 = steps["lat1"][alive]
    assert lon1.size > 0

    lon_edges: List[float] = []
    lat_edges: List[float] = []
    for gspec in sec["grids"].values():
        ll = gspec["lonlat"]
        lo0, lo1, los = ll["lon"]
        la0, la1, las = ll["lat"]
        lon_edges.extend((lo0 + np.arange(int(round((lo1 - lo0) / los)) + 1) * los).tolist())
        lat_edges.extend((la0 + np.arange(int(round((la1 - la0) / las)) + 1) * las).tolist())
    for it in sec["items"]:
        if it["type"] == "crossings":
            for ln in it["lines"]["inline"]:
                for x, _y in ln["coords"]:
                    lon_edges.append(float(x))

    lon_arr = np.asarray(lon_edges, dtype=np.float64)
    lat_arr = np.asarray(lat_edges, dtype=np.float64)
    min_dlon = float(np.min(np.abs(lon1[:, None] - lon_arr[None, :])))
    min_dlat = float(np.min(np.abs(lat1[:, None] - lat_arr[None, :])))
    assert min_dlon >= 1e-2, f"step end too close to a longitude edge/line: {min_dlon}"
    assert min_dlat >= 1e-2, f"step end too close to a latitude edge: {min_dlat}"

    fspec = sec["fields"]["f2"]
    fgrid = O._LonLatGrid(sec["grids"][fspec["grid"]]["lonlat"])
    fld = O._Field(fspec, fgrid)
    for it in sec["items"]:
        if it["type"] != "field_events":
            continue
        vals = res["view"]["gen"]["coords"][it["name"]]["value"][0]
        min_df = math.inf
        for e in range(fld.n_entries):
            for x, y in zip(lon1.tolist(), lat1.tolist()):
                fv = fld.at(e, x, y)
                if math.isfinite(fv):
                    min_df = min(min_df, float(np.min(np.abs(vals - fv))))
        assert min_df >= 1e-6, f"step end too close to a level-set value of {it['name']}: {min_df}"


def _assert_rotated_analytic_flow(cfg: dict, res: dict) -> None:
    """Check that geographic velocities and time-varying scalar properties in
    the rotated run match the analytic geographic flow (catches a missing
    vector rotation or a uniform time offset)."""
    attrs = res["attrs"]
    t_g0 = float.fromhex(attrs["t_g0_hex"])
    dt = float(attrs["dt"])
    direction = int(attrs["direction"])
    steps = res["steps"]
    a0, alon, alat, az, at = ROT_THETAO

    checked_uv = 0
    checked_t = 0
    for rec in res["dump"]:
        g = int(rec["g"])
        where = str(rec["where"])
        q = str(rec["quantity"])
        t = t_g0 + (g + (0 if where == "start" else 1)) * dt * direction
        lon = steps["lon0" if where == "start" else "lon1"][g, rec["index"]]
        lat = steps["lat0" if where == "start" else "lat1"][g, rec["index"]]
        z = steps["z0" if where == "start" else "z1"][g, rec["index"]]
        val = np.asarray(rec["value"], dtype=np.float64)
        if q == "u":
            np.testing.assert_allclose(val, ROT_U, rtol=0.0, atol=1e-3,
                                       err_msg=f"rotated u at step {g} {where}")
            checked_uv += val.size
        elif q == "v":
            np.testing.assert_allclose(val, ROT_V, rtol=0.0, atol=1e-3,
                                       err_msg=f"rotated v at step {g} {where}")
            checked_uv += val.size
        elif q == "thetao":
            want = a0 + alon * (lon - 5.0) + alat * (lat - 5.0) + az * z + at * t
            np.testing.assert_allclose(val, want, rtol=0.0, atol=1e-3,
                                       err_msg=f"rotated thetao at step {g} {where}")
            checked_t += val.size
    assert checked_uv > 0 and checked_t > 0


# ---------------------------------------------------------------------------
# Parametrized oracle runs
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
    cfg = _build_case(tmp_path, case)
    try:
        res = _run_case(cfg, tmp_path)
    finally:
        if case.get("rotated"):
            cfg["case"].ds.close()

    if case.get("rotated"):
        _assert_rotated_design_margins(cfg, res)
        _assert_rotated_analytic_flow(cfg, res)

    assert_store_equals_oracle(res["view"], res["oracle"], rotated=bool(case.get("rotated")))

    # Preconditions: every item produced non-trivial counts / rows.
    gen = res["view"]["gen"]
    rows = res["view"]["rows"]
    assert int(gen["dense"]["sums_cell"]["n"][0].sum()) > 0
    assert int(gen["dense"]["sums_lab"]["n"][0].sum()) > 0
    assert int(gen["dense"]["fe_holds"]["count"][0].sum()) > 0
    assert int(gen["dense"]["fe_lpe"]["count"][0].sum()) > 0
    assert rows["sec_props"]["g"].size > 0
    assert rows["fe_holds__holds"]["g"].size > 0
    assert rows["fe_holds__values"]["g"].size > 0
    assert rows["fe_holds__status"]["g"].size > 0
    assert rows["fe_lpe__values"]["g"].size > 0
    if cfg["three_d"]:
        assert rows["h35"]["g"].size > 0
    if not case.get("rotated"):
        assert int(gen["dense"]["sums_cell"]["outside"][0].sum()) > 0
        assert int(gen["dense"]["sums_cell"]["invalid"][0].sum()) > 0
        assert int(gen["dense"]["sums_cell"]["beyond"][0].sum()) > 0
        assert int(gen["dense"]["fe_holds"]["from_start"][0].sum()) > 0
        assert int(gen["dense"]["fe_holds"]["failed"][0].sum()) > 0
        assert int(gen["tables"]["fe_holds"]["particle"][0].size) > 0
    if case.get("beaching"):
        unres = gen["dense"]["fe_holds"]["unresolved"][0]
        assert int(unres[..., O.CAUSE_BEACHED].sum()) > 0


# ---------------------------------------------------------------------------
# Sampler dump coverage and oracle discrimination
# ---------------------------------------------------------------------------

def test_dump_is_what_the_oracle_needs(tmp_path):
    """Every (particle, quantity, step end) of an eligible particle for sums
    (and start/end of logged event particles) is present in the sampler dump,
    while ``z`` and ``age`` never enter it."""
    cfg = _build_case(tmp_path, dict(dim=3, direction=+1))
    res = _run_case(cfg, tmp_path)
    steps = res["steps"]
    dump = res["dump"]
    n_steps, n_part = steps["status1"].shape

    # z and age are answered from the states, never the forcing sampler.
    dumped_quantities = {str(r["quantity"]) for r in dump}
    assert "z" not in dumped_quantities and "age" not in dumped_quantities
    assert {"u", "v", "w", "thetao", "so"} <= dumped_quantities

    # Index the dump and check every eligible (g, p) of sums_cell (every_steps=2,
    # min_follow_up_days=0.04) and sums_lab (every_steps=1).
    idx = O._SampleIndex(dump, steps, np.maximum(steps["release_step"], 0))
    clock = O._Clock(res["attrs"])
    dt = clock.dt
    planned = cfg["n_steps"]

    checked_cell = 0
    for g in range(n_steps):
        if (g + 1) % 2 != 0:
            continue
        if (planned - (g + 1)) * dt < 0.04 * 86400.0:
            continue
        for p in range(n_part):
            if int(steps["status1"][g, p]) != ALIVE:
                continue
            for q in ("u", "v", "w", "thetao"):
                assert idx.has(q, "end", g, p), (g, p, q)
                checked_cell += 1
    assert checked_cell > 0

    checked_lab = 0
    for g in range(n_steps):
        for p in range(n_part):
            if int(steps["status1"][g, p]) != ALIVE:
                continue
            for q in ("u", "so"):
                assert idx.has(q, "end", g, p), (g, p, q)
                checked_lab += 1
    assert checked_lab > 0

    # Every logged crossing / horizon row particle has start and end samples.
    rows = res["view"]["rows"]
    for sid, props in (("sec_props", ("thetao", "u", "v", "w")),
                       ("h35", ("thetao", "w", "u"))):
        r = rows[sid]
        assert r["g"].size > 0
        for p, g in zip(r["particle"].tolist(), r["g"].tolist()):
            for q in props:
                assert idx.has(q, "start", g, p), (sid, g, p, q, "start")
                assert idx.has(q, "end", g, p), (sid, g, p, q, "end")


def test_oracle_rejects_a_wrong_store(tmp_path):
    """Changing one count in a copy of the store turns the oracle comparison
    red and names the altered array."""
    import zarr

    cfg = _build_case(tmp_path, dict(dim=2, direction=+1))
    res = _run_case(cfg, tmp_path)
    assert_store_equals_oracle(res["view"], res["oracle"])

    bad_store = tmp_path / "wrong_stats.zarr"
    shutil.copytree(res["store"], bad_store)
    root = zarr.open_group(str(bad_store), mode="r+")
    arr = root["gen_000001/dense/sums_cell/n"]
    data = np.asarray(arr[...])
    flat = data.ravel()
    nz = np.flatnonzero(flat > 0)
    assert nz.size > 0
    flat[nz[0]] += 1
    arr[...] = flat.reshape(data.shape)

    bad_view = _store_view(bad_store, verify=False)
    with pytest.raises(AssertionError, match=r"sums_cell\.n"):
        assert_store_equals_oracle(bad_view, res["oracle"])


# ---------------------------------------------------------------------------
# The additions: the three instants of a hold row, change sums, the home rule,
# delta sums of sums items, field_excursions and the derived sigma2
# ---------------------------------------------------------------------------

#: The derived potential density of the additions' cases.
ADD_DERIVED = {"sigma2": {"formula": "sigma2_teos10", "theta": "thetao", "salinity": "so"}}
#: Steps of the additions' runs and the maximum age (steps) of their particles.
ADD_STEPS = 24
ADD_MAX_AGE = 20


def _write_saw_field(path: Path, x0: float, x1: float) -> str:
    """The two entries of :func:`_write_two_entry_field` (with its NaN patch)
    and a third: a sawtooth in longitude (period 0.2 deg, a slow rise of 0.4
    over 0.17 deg, a fall of 0.4 over 0.03 deg) plus ``0.08 (lat - 5)``, on a
    0.01-degree grid.  Over its crests a step may pass an offset late, and
    the next step cross the level and pass the opposite offset early."""
    step = 0.01
    _p, _lon, _lat, two = _write_two_entry_field(path.with_suffix(".two.nc"), x0, x1,
                                                 step=0.05, with_gap=True)
    n = int(round((x1 - x0) / step))
    lon_c = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    lat_c = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    gx, gy = np.meshgrid(lon_c, lat_c)
    src = xr.open_dataset(path.with_suffix(".two.nc"))
    try:
        e01 = src["val"].interp(lon=lon_c, lat=lat_c).values
    finally:
        src.close()
    u = np.mod(gx - x0, 0.2) / 0.2
    saw = np.where(u < 0.85, -0.2 + 0.4 * u / 0.85, 0.2 - 0.4 * (u - 0.85) / 0.15)
    saw = saw + 0.08 * (gy - 5.0)
    data = np.concatenate([e01, saw[None]], axis=0).astype(np.float64)
    xr.Dataset({"val": (("field", "lat", "lon"), data)},
               coords={"lon": lon_c, "lat": lat_c}).to_netcdf(path)
    return str(path)


def _additions_case(tmp: Path, *, large: bool, beaching: bool = False,
                    saw: bool = False) -> dict:
    """The 3-D node case with the two-entry field and potential temperature in
    kelvin, NaN at one node and for two records in the west column.

    ``large``: 2500 particles released at step 0 and at step 18 (the steps
    without a release take the fast kernels of ``field_events``); else 16
    particles released at steps 0, 3 and 6 (the general path)."""
    x0, x1 = 4.0, 6.0
    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0] * 3

    def depth_fn(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        if beaching:
            d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d

    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth_fn,
                         calendar="proleptic_gregorian", scalars=True, node_velocity=True)
    # 90 m deep up to the strip: particles below 1 m pass over it
    case.mesh.metadata["elem_bed"] = np.asarray(case.mesh.depth)[case.mesh.elem_nodes].max(axis=1)
    ds = case.ds.copy(deep=True)
    w_rec = 2.5e-3 * np.cos(2.0 * np.pi * np.arange(len(eta)) / 10.0)
    ds["w"][:] = w_rec[:, None, None]
    # three times the speed: a step often crosses a level and passes an offset
    ds["unod"][:] = 3.0 * ds["unod"].values
    ds["vnod"][:] = 3.0 * ds["vnod"].values
    theta_k = ds["thetao"].values + 273.15
    nan_idx = int(np.argmin((case.mesh.nodes_lon - 4.5) ** 2 + (case.mesh.nodes_lat - 5.5) ** 2))
    theta_k[:, :, nan_idx] = np.nan
    # two records without potential temperature in the west column: samples
    # there are NaN for a few steps (invalid changes and drifts)
    theta_k[8:10, :, np.asarray(case.mesh.nodes_lon) <= 4.5] = np.nan
    ds["thetao"] = (ds["thetao"].dims, theta_k, {"units": "K"})
    case = dataclasses.replace(case, ds=ds)

    if large:
        n_side = 50
        g = np.linspace(4.06, 5.94, n_side)
        lon, lat = (a.ravel() for a in np.meshgrid(g, g))
        z = 6.0 + 78.0 * ((np.arange(lon.size) * 37) % 101) / 100.0
        rel = np.where(np.arange(lon.size) % 10 == 3, 18, 0).astype(np.int32)
    else:
        seeds = [
            (4.75, 4.55, 32.0, 0), (4.85, 4.85, 38.0, 3), (4.95, 5.15, 34.0, 6),
            (5.10, 5.35, 36.0, 0), (5.20, 4.70, 28.0, 3), (5.30, 5.00, 40.0, 0),
            (5.45, 4.65, 0.4, 0), (5.45, 5.35, 0.5, 3), (4.25, 4.25, 25.0, 0),
            (4.52, 5.48, 25.0, 0), (5.75, 4.25, 20.0, 0), (5.96, 4.40, 15.0, 0),
            (4.04, 4.40, 15.0, 0), (5.05, 5.65, 72.0, 6),
            (4.90, 5.02, 30.0, 0),   # runs into the field's NaN patch (a gap)
            (5.08, 5.03, 26.0, 3),   # released in the patch, leaves it (after_gap)
        ]
        lon, lat, z, rel_d = (np.array(c, dtype=np.float64) for c in zip(*seeds))
        rel = rel_d.astype(np.int32)
    lon, lat, z = (np.asarray(a, dtype=np.float64) for a in (lon, lat, z))
    from tests._gen_golden_3d import _init_state
    init = _init_state(case.mesh, lon, lat, z).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    beach_cfg = (
        BeachingConfig(enabled=True, criteria=["depth", "stochastic"], depth_min=0.3,
                       use_eta=True, t_beach=7200.0, resuspension="auto_or_stochastic",
                       t_resuspend=5400.0, min_wet_steps=1, seed=4242)
        if beaching else BeachingConfig(enabled=False)
    )
    numerics = NumericsConfig(
        dt=1800.0, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, beaching=beach_cfg, output_freq=1,
    )
    if saw:
        field_path = _write_saw_field(tmp / "field.nc", x0 - 0.1, x1 + 0.1)
        f_step = 0.01
    else:
        field_path, _l, _a, _d = _write_two_entry_field(tmp / "field.nc", x0 - 0.1, x1 + 0.1,
                                                        step=0.05, with_gap=True)
        f_step = 0.05
    lab_path = _write_two_layer_labels(tmp / "labels.nc", x0, x1, step=0.5)
    section: Dict[str, Any] = {
        "variables": ["thetao", "so"],
        "derived": copy.deepcopy(ADD_DERIVED),
        "quantities": {
            "thetao": {"quantum": 0.01, "max": 400.0},
            "so": {"quantum": 0.01, "max": 50.0},
            "sigma2": {"quantum": 1.0e-5, "max": 50.0},
            "change_sigma2": {"max": 0.2},
            "change_thetao": {"max": 0.1},
            "delta_sigma2": {"max": 0.01},
        },
        "beyond_max": "count",
        "weights": {"quantum": 0.25},
        "grids": {
            "lab": {"lonlat": {"lon": [x0, x1, 0.5], "lat": [x0, x1, 0.5]}},
            "fgrid": {"lonlat": {"lon": [x0 - 0.1, x1 + 0.1, f_step],
                                 "lat": [x0 - 0.1, x1 + 0.1, f_step]}},
        },
        "labels": {"layered": {"grid": "lab", "var": "label", "file": lab_path}},
        "fields": {"f2": {"grid": "fgrid", "file": field_path, "var": "val"}},
        "windows": {"d": {"every": "1D"}},
        "age_bins": {"a": {"every_days": 0.125, "max_days": 0.5}},
        "depth_bins": {"layers": [0.0, 20.0, 45.0, 80.0]},
        "cohorts": {"by": ["release_time", "release_depth"],
                    "release_depth": {"edges_m": [0.0, 35.0, 70.0]}},
        "items": [],
    }
    return dict(case=case, init=init, numerics=numerics, n_steps=ADD_STEPS, direction=1,
                three_d=True, rotated=False, section=section, x0=x0, x1=x1,
                large=large)


def _run_additions(cfg: dict, tmp: Path, *, max_age_steps: Optional[int] = ADD_MAX_AGE,
                   name: str = "run") -> dict:
    """Run a case with the trajectory at every step and the sampler dump,
    and the oracle of its section."""
    import warnings

    from kelp.core.config import TimeConfig
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter, load_trajectories

    traj = tmp / f"{name}.nc"
    store = tmp / f"{name}_stats.zarr"
    dump: List[dict] = []
    n_part = cfg["init"].n_particles
    weights = _weights(n_part)
    case = cfg["case"]
    numerics = cfg["numerics"]
    direction = int(cfg["direction"])
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start_time_idx = 0 if direction > 0 else n_time - 1
    kw: Dict[str, Any] = {}
    if max_age_steps is not None:
        kw["time"] = TimeConfig(max_age_days=max_age_steps * float(numerics.dt) / 86400.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stats = synth.stats_for(cfg["section"], case, tmp, n_particles=n_part,
                                planned_steps=cfg["n_steps"], numerics=numerics,
                                output_path=str(store), particle_weights=weights,
                                sample_dump=dump, **kw)
    stats.preflight(
        state=cfg["init"], mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=start_time_idx,
        file_times=case.file_times, n_time_total=n_time, on_exhausted="stop",
        temporal_interp=True, dt=float(numerics.dt), direction=direction,
        start_step_i=0, n_steps=cfg["n_steps"], particle_offset=0, realization_id=0,
    )
    writer = TrajectoryWriter(str(traj), n_part)
    writer.open()
    try:
        run_single_realization(
            case.mesh, case.ds, case.reader, cfg["init"], mode, numerics,
            writer=writer, start_time_idx=start_time_idx, n_steps=cfg["n_steps"],
            n_time_total=n_time, verbose=False, checkpoint_freq=0,
            temporal_interp=True, file_times=case.file_times, file_dt=case.file_dt,
            sim_time_start=None, start_step_i=0, particle_offset=0,
            realization_id=0, stats=stats, sample_vars=list(stats.read_vars()) or None,
            max_age_steps=max_age_steps,
        )
    finally:
        writer.close()
    view = _store_view(store)
    attrs = view["gen"]["root_attrs"]
    steps = O.steps_from_records(load_trajectories(str(traj)),
                                 t_g0=float.fromhex(attrs["t_g0_hex"]),
                                 dt=float(attrs["dt"]), direction=int(attrs["direction"]))
    store_values = {
        it["name"]: view["gen"]["coords"][it["name"]]["value"][0]
        for it in cfg["section"]["items"]
        if it["type"] in ("field_events", "field_excursions")
        and "value" in view["gen"]["coords"][it["name"]]
    }
    units = {v: str(case.ds[v].attrs.get("units")) for v in cfg["section"]["variables"]}
    orc = O.oracle(
        cfg["section"], steps, clock_attrs=attrs, planned_steps=cfg["n_steps"],
        particle_offset=0, three_d=True, reason=steps.get("reason1"),
        particle_weights=weights, samples=dump, store_values=store_values,
        expiry=max_age_steps is not None, variable_units=units,
    )
    return dict(store=store, dump=dump, weights=weights, view=view, steps=steps,
                oracle=orc, attrs=attrs)


#: The holds of the instants case: a side hold and its home twin (shorter
#: than one step), an offset hold of any candidate, an immediate side hold
#: and a hold at the level crossing itself.
ADD_HOLDS = [
    {"offset": 0.03, "days": 0.01, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.03, "days": 0.01, "hold": "home", "candidate": "first", "log": True},
    {"offset": 0.05, "days": 0.0625, "hold": "offset", "candidate": "any", "log": True},
    {"offset": 0.10, "days": 0.0, "hold": "side", "candidate": "first", "log": True},
    {"offset": 0.0, "days": 0.0625, "hold": "side", "candidate": "first", "log": False},
]


def _instants_items() -> List[dict]:
    """A logged item with the three instants and default change sums, labels
    with two layers in its keys, and an unlogged weighted item whose change
    sums have keys and products of their own (it samples for them alone)."""
    return [
        {"name": "fe_x", "type": "field_events", "field": "f2",
         "levels": [-0.10, 0.0, 0.10], "holds": copy.deepcopy(ADD_HOLDS),
         "labels": "layered", "window": "d",
         "by": ["hold", "field", "level", "direction", "label", "window"],
         "log": True, "log_instants": True, "log_properties": ["sigma2", "thetao"],
         "change_sums": True, "pending_capacity": 16.0},
        {"name": "fe_c", "type": "field_events", "field": "f2",
         "levels": [0.0], "holds": copy.deepcopy(ADD_HOLDS[:3]),
         "depth_bins": "layers", "age_bins": "a",
         "by": ["hold", "field", "direction", "depth", "cohort", "age"],
         "log": False, "log_properties": ["so", "sigma2"], "weighted": True,
         "change_sums": {"by": ["hold", "depth", "cohort"],
                         "products": [["sigma2", "z"], ["so", "so"]]},
         "pending_capacity": 16.0},
    ]


def _delta_items() -> List[dict]:
    """Drift sums: per cell, depth, window and cohort every second step with a
    follow-up cutoff (weighted), and per label layer every step."""
    return [
        {"name": "dsum_cell", "type": "sums", "grid": "lab", "window": "d",
         "depth_bins": "layers",
         "by": ["cell", "depth", "window", "cohort"],
         "quantities": ["delta_sigma2", "delta_thetao", "delta_z"],
         "products": [["delta_sigma2", "delta_sigma2"], ["delta_sigma2", "delta_z"]],
         "weighted": True, "every_steps": 2, "min_follow_up_days": 0.04},
        {"name": "dsum_lab", "type": "sums", "labels": "layered", "by": ["label"],
         "quantities": ["delta_so", "delta_sigma2"],
         "products": [["delta_so", "delta_sigma2"]]},
    ]


def _excursion_items() -> List[dict]:
    """Excursions by field, level, side, the release side, the label at the
    begin (one layer per entry) and the depth at the end (weighted); and by
    side, window, cohort and age at the end."""
    return [
        {"name": "fx_a", "type": "field_excursions", "field": "f2",
         "levels": [-0.10, 0.0, 0.10], "offsets": [0.05, 0.10, 0.15],
         "duration_edges_days": [0.0, 0.01, 0.03, 0.0625, 0.1, 0.3],
         "labels": "layered", "label_per_entry": True, "depth_bins": "layers",
         "by": ["field", "level", "side", "release_side", "label", "depth"],
         "weighted": True},
        {"name": "fx_b", "type": "field_excursions", "field": "f2",
         "levels": [0.0], "offsets": [0.02, 0.05],
         "duration_edges_days": [0.0, 0.02, 0.05, 0.1, 0.125, 0.2, 0.5],
         "window": "d", "age_bins": "a",
         "by": ["side", "window", "cohort", "age"]},
    ]


ADD_CASES = [pytest.param(False, id="general_path"), pytest.param(True, id="fast_path")]


@pytest.mark.parametrize("large", ADD_CASES)
def test_oracle_instants_change_and_home(large, tmp_path):
    """Hold rows with the three instants, the pending table, change sums and
    a home hold beside its side twin, with expiry, equal the every-step oracle.

    The oracle takes the level crossing of each decided candidate from its
    interval, the decision samples from the dump (sigma2 from the dumped
    potential temperature in kelvin and salinity), ``max_offset`` from the
    field at every crossing-eligible step end, the change sums in Python
    integers from the two rounded endpoints, and the home filter as a
    sequential pass over the side decisions of each (particle, entry, level).
    """
    cfg = _additions_case(tmp_path, large=large, beaching=not large, saw=True)
    cfg["section"]["items"] = _instants_items()
    res = _run_additions(cfg, tmp_path)
    assert_store_equals_oracle(res["view"], res["oracle"])

    gen, rows = res["view"]["gen"], res["view"]["rows"]
    steps = res["steps"]
    hrows = rows["fe_x__holds"]
    fx, fc = gen["dense"]["fe_x"], gen["dense"]["fe_c"]
    # preconditions: every rule had something to do
    assert int(fx["count"][0].sum()) > 0 and int(fc["count"][0].sum()) > 0
    assert int(fx["returned"][0].sum()) + int(fx["returned_outside"][0].sum()) > 0
    assert int(fx["change_n"][0].sum()) > 0 and int(fc["change_n"][0].sum()) > 0
    assert int(fx["change_invalid"][0].sum()) + int(fc["change_invalid"][0].sum()) > 0
    assert int(np.sum(hrows["home_change"] == 1)) > 0 and int(np.sum(hrows["home_change"] == 0)) > 0
    assert int(np.sum(hrows["kind"] == O.HOLD_KIND_EXPIRED)) > 0
    assert int(np.sum(hrows["at_g"] > hrows["x_g"])) > 0
    assert int(np.sum(np.isnan(hrows["at_prop_sigma2"]))) > 0
    assert int(np.sum(np.isfinite(hrows["at_prop_sigma2"]))) > 0
    assert int(gen["tables"]["fe_x"]["particle"][0].size) > 0
    s0, s1 = steps["status0"], steps["status1"]
    assert int(np.sum((s0 == ALIVE) & (s1 == O.EXPIRED))) > 0
    if large:
        assert steps["status1"].shape[1] >= 2048
        # a home decision at a level crossing and the scan's in the same step
        home = (hrows["hold"] == 1) & (hrows["kind"] == O.HOLD_KIND_CONFIRMED)
        keys = list(zip(hrows["particle"][home].tolist(), hrows["field"][home].tolist(),
                        hrows["level"][home].tolist(), hrows["at_g"][home].tolist()))
        assert len(keys) > len(set(keys)), "no step with two decisions of the home hold"
    else:
        assert int(np.sum((s0 == BEACHED) & (s1 == O.EXPIRED))) > 0
        assert int(fx["unresolved"][0][..., O.CAUSE_BEACHED].sum()) > 0

    # the home twin balances with its side twin; max_offset reaches the offset
    for item in ("fe_x", "fe_c"):
        d = gen["dense"][item]
        for arr in ("count", "returned", "failed", "unresolved", "from_start"):
            dims = d[arr][1]
            assert dims[0] == "hold"
        np.testing.assert_array_equal(d["count"][0][1] + d["returned"][0][1], d["count"][0][0])
        for arr in ("failed", "unresolved", "from_start"):
            np.testing.assert_array_equal(d[arr][0][1], d[arr][0][0])
    conf = hrows["kind"] == O.HOLD_KIND_CONFIRMED
    offs = np.array([h["offset"] for h in ADD_HOLDS])[hrows["hold"]]
    assert np.all(hrows["max_offset"][conf] >= offs[conf])
    # change sums with the item's keys balance with count
    np.testing.assert_array_equal(
        fx["change_n"][0] + fx["change_invalid"][0] + fx["change_beyond"][0], fx["count"][0])


def test_oracle_delta_sums(tmp_path):
    """Drift sums of sigma2, potential temperature, salinity and depth equal
    the every-step oracle: ``rint(x1 / q) - rint(x0 / q)`` of the start and end
    samples of each step from ALIVE to ALIVE (the release step counts; the
    stranding, resting, resuspension, leaving and expiry steps do not), binned
    at the step end, invalid on a NaN endpoint, beyond its bound."""
    cfg = _additions_case(tmp_path, large=False, beaching=True)
    cfg["section"]["items"] = _delta_items()
    res = _run_additions(cfg, tmp_path)
    assert_store_equals_oracle(res["view"], res["oracle"])

    gen, steps = res["view"]["gen"], res["steps"]
    s0, s1 = steps["status0"], steps["status1"]
    cell, lab = gen["dense"]["dsum_cell"], gen["dense"]["dsum_lab"]
    # preconditions: strandings, resuspensions, expiry, invalid and beyond samples
    for a, b in ((ALIVE, BEACHED), (BEACHED, ALIVE), (ALIVE, O.EXPIRED), (BEACHED, O.EXPIRED)):
        assert int(np.sum((s0 == a) & (s1 == b))) > 0, (a, b)
    assert int(cell["n"][0].sum()) > 0 and int(lab["n"][0].sum()) > 0
    assert int(cell["invalid"][0].sum()) > 0 and int(lab["invalid"][0].sum()) > 0
    assert int(cell["beyond"][0].sum()) + int(lab["beyond"][0].sum()) > 0
    assert int(cell["outside"][0].sum()) > 0
    # every ALIVE -> ALIVE step of the label item is counted once per layer
    n_alive = int(np.sum((s0 == ALIVE) & (s1 == ALIVE)))
    for layer in range(2):
        got = sum(int(lab[a][0][layer].sum()) for a in ("n", "invalid", "beyond"))
        assert got + int(lab["outside"][0][layer]) == n_alive, layer


def test_oracle_field_excursions(tmp_path):
    """field_excursions with labels at the begin (one layer per entry), the
    release side, the depth, window and age at the end, cohorts, weights,
    strandings, resuspensions and expiry equal the every-step oracle's
    intervals (built from the trajectory, the field and the five rules of a
    step, independently of the ``field_events`` streams)."""
    cfg = _additions_case(tmp_path, large=False, beaching=True)
    cfg["section"]["items"] = _excursion_items()
    res = _run_additions(cfg, tmp_path)
    assert_store_equals_oracle(res["view"], res["oracle"])

    gen = res["view"]["gen"]
    a, a_dims = gen["dense"]["fx_a"]["intervals"]
    b, b_dims = gen["dense"]["fx_b"]["intervals"]
    ends = [str(x) for x in gen["coords"]["fx_a"]["end"][0]]

    def total(arr, dims, dim, idx):
        return int(np.take(arr, idx, axis=list(dims).index(dim)).sum())

    # preconditions: every end cause, both begin kinds, offsets passed, open intervals
    for cause in ("crossing", "gap", "beached", "outside", "expired"):
        assert total(a, a_dims, "end", ends.index(cause)) + total(
            b, b_dims, "end", ends.index(cause)) > 0, cause
    for k in range(2):
        assert total(a, a_dims, "begin", k) > 0, k
    assert total(a, a_dims, "offset", 0) > 0
    assert int(a.sum()) > total(a, a_dims, "offset", 0)
    assert int(gen["dense"]["fx_a"]["intervals_outside"][0]) > 0
    assert int(b.sum()) > 0
