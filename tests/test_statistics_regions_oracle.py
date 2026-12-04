"""Every-step NumPy oracle checks for ``regions`` and ``age_moments`` items.

Each scenario runs the tracker once at ``output_freq: 1`` with a statistics set
and a sampler dump, then recomputes every ``regions`` and ``age_moments``
output from the trajectory records, the label/field/reference files and the
sampler dump via :func:`tests._stats_oracle.oracle`.

* Integers, step indices (``*_n``), event ``g`` and ``frac`` match exactly.
* Floating-point row columns (``lon``, ``lat``, ``z``, ``prop_*``) and
  coordinates match bit for bit.
* Preconditions assert that every exercised regime (entries by release, step-end
  entries and exits across all causes and sources, re-entries, beaching and
  resuspension, open stays, antimeridian turns, eddy references, outside/invalid/
  beyond/ended/no_cohort/no_field counts, and weighted twins) is non-empty.
"""
from __future__ import annotations

import copy
import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from kelp.core.config import BeachingConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from tests import _stats_oracle as O
from tests import _stats_synth as synth
from tests import _stats_tracks as tracks
from tests._bitwise import assert_bitwise
from tests.test_statistics_oracle import (
    _store_view,
    assert_store_equals_oracle,
)

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

#: Weight quantum for weighted items in the oracle runs.
W_QUANTUM = 0.25


def _weights(n: int) -> np.ndarray:
    """Signed weights with a zero entry and a half-quantum tie at index 1."""
    k = ((5 * np.arange(n)) % 11 - 3).astype(np.float64)
    w = W_QUANTUM * k - 0.25 * W_QUANTUM * np.sign(k)
    if n > 1:
        w[1] = W_QUANTUM * k[1] + 0.5 * W_QUANTUM
    if n > 5:
        w[5] = 0.0
    return w


def _write_layered_labels(path: Path, x0: float, x1: float, step: float = 0.5) -> str:
    """Two label layers on ``[x0, x1]`` with shared label values 0 and 1.

    Layer 0 assigns 0 to the west strip and 1 to the central strip, -1 outside.
    Layer 1 assigns 0 to the south strip and 1 to the overlapping east strip,
    so particles can occupy regions with the same label value in both layers.
    """
    import xarray as xr

    n = int(round((x1 - x0) / step))
    centres = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    lon, lat = np.meshgrid(centres, centres)
    span = x1 - x0
    layer0 = np.full(lon.shape, -1, dtype=np.int32)
    layer0[(lon >= x0 + 0.2 * span) & (lon < x0 + 0.5 * span)] = 0
    layer0[(lon >= x0 + 0.5 * span) & (lon < x0 + 0.8 * span)] = 1
    layer1 = np.full(lon.shape, -1, dtype=np.int32)
    layer1[(lat >= x0 + 0.15 * span) & (lat < x0 + 0.55 * span)
           & (lon >= x0) & (lon < x0 + 0.75 * span)] = 0
    layer1[(lat >= x0 + 0.55 * span) & (lat < x0 + 0.9 * span)
           & (lon >= x0 + 0.25 * span) & (lon < x0 + 0.85 * span)] = 1
    xr.Dataset(
        {"label": (("layer", "lat", "lon"), np.stack([layer0, layer1]))},
        coords={"lon": centres, "lat": centres},
    ).to_netcdf(path)
    return str(path)


def _write_fields(tmp: Path, lon_spec: List[float], lat_spec: List[float],
                  centres_ref: Tuple[float, float, float],
                  *, nan_corner: bool = True) -> Tuple[str, str]:
    """Write 3-entry ``across`` and ``along`` NetCDF fields on a lon-lat grid."""
    import xarray as xr

    lo0, lo1, los = lon_spec
    la0, la1, las = lat_spec
    nlon = int(round((lo1 - lo0) / los))
    nlat = int(round((la1 - la0) / las))
    lon_c = lo0 + 0.5 * los + los * np.arange(nlon, dtype=np.float64)
    lat_c = la0 + 0.5 * las + las * np.arange(nlat, dtype=np.float64)
    glon, glat = np.meshgrid(lon_c, lat_c)
    c0, c1, c2 = centres_ref
    across = np.stack([glat - c0, glat - c1, glat - c2], axis=0).astype(np.float64)
    if nan_corner and nlat >= 3 and nlon >= 3:
        # One NaN corner in entry 1 to exercise invalid_field on an interior point.
        across[1, nlat // 2, nlon - 1] = np.nan
    mid_lon = 0.5 * (lo0 + lo1)
    along = np.stack([glon - (mid_lon - 0.3), glon - mid_lon, glon - (mid_lon + 0.3)],
                     axis=0).astype(np.float64)
    p_across = tmp / "field_across.nc"
    p_along = tmp / "field_along.nc"
    xr.Dataset(
        {"f_across": (("field", "lat", "lon"), across)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(p_across)
    xr.Dataset(
        {"f_along": (("field", "lat", "lon"), along)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(p_along)
    return str(p_across), str(p_along)


def _write_reference_3d(path: Path, lon_spec: List[float], lat_spec: List[float],
                        n_layers: int) -> str:
    """Write a 3-D velocity reference ``(layer, lat, lon)`` with one NaN cell."""
    import xarray as xr

    lo0, lo1, los = lon_spec
    la0, la1, las = lat_spec
    nlon = int(round((lo1 - lo0) / los))
    nlat = int(round((la1 - la0) / las))
    lon_c = lo0 + 0.5 * los + los * np.arange(nlon, dtype=np.float64)
    lat_c = la0 + 0.5 * las + las * np.arange(nlat, dtype=np.float64)
    glon, glat = np.meshgrid(lon_c, lat_c)
    layers = np.arange(n_layers, dtype=np.float64)[:, None, None]
    u_ref = (0.12 + 0.01 * (glon[None] - 5.0) - 0.02 * layers).astype(np.float64)
    v_ref = (0.02 + 0.005 * (glat[None] - 5.0) + 0.01 * layers).astype(np.float64)
    # One NaN cell in layer 0 (at j=1, i=1, inside the field hull) to exercise invalid_vel / invalid_davis.
    u_ref[0, 1, 1] = np.nan
    xr.Dataset(
        {"u_mean": (("layer", "lat", "lon"), u_ref),
         "v_mean": (("layer", "lat", "lon"), v_ref)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(path)
    return str(path)


def _run_and_compare(
    *,
    tmp: Path,
    case: synth.Case,
    init,
    numerics: NumericsConfig,
    n_steps: int,
    direction: int,
    section: dict,
    three_d: bool,
    particle_weights: Optional[np.ndarray] = None,
) -> dict:
    """Execute one run with a sampler dump, build the oracle and compare."""
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter, load_trajectories

    traj_path = tmp / "traj.nc"
    store_path = tmp / "run_stats.zarr"
    dump: List[dict] = []
    stats = synth.stats_for(
        section, case, tmp, n_particles=init.n_particles, planned_steps=n_steps,
        numerics=numerics, output_path=str(store_path),
        particle_weights=particle_weights, sample_dump=dump,
    )
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start_time_idx = 0 if direction > 0 else n_time - 1
    sample_vars = list(mode.sample_vars)
    for var_name in stats.read_vars():
        if var_name not in sample_vars:
            sample_vars.append(var_name)
    stats.preflight(
        state=init, mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
        sim_time_start=None, start_time_idx=start_time_idx,
        file_times=case.file_times, n_time_total=n_time, on_exhausted="stop",
        temporal_interp=True, dt=float(numerics.dt), direction=int(direction),
        start_step_i=0, n_steps=n_steps, particle_offset=0, realization_id=0,
    )
    writer = TrajectoryWriter(str(traj_path), init.n_particles)
    writer.open()
    try:
        run_single_realization(
            case.mesh, case.ds, case.reader, init, mode, numerics,
            writer=writer, start_time_idx=start_time_idx, n_steps=n_steps,
            n_time_total=n_time, verbose=False, temporal_interp=True,
            file_times=case.file_times, file_dt=case.file_dt,
            particle_offset=0, sample_vars=sample_vars or None, stats=stats,
        )
    finally:
        writer.close()
    view = _store_view(store_path)
    attrs = view["gen"]["root_attrs"]
    traj = load_trajectories(str(traj_path))
    steps = O.steps_from_records(
        traj, t_g0=float.fromhex(attrs["t_g0_hex"]),
        dt=float(attrs["dt"]), direction=int(attrs["direction"]),
    )
    orc = O.oracle(
        section, steps, clock_attrs=attrs, planned_steps=n_steps,
        particle_offset=0, three_d=three_d, reason=steps.get("reason1"),
        particle_weights=particle_weights, samples=dump,
    )
    return {"store": view, "oracle": orc, "steps": steps, "dump": dump,
            "store_path": store_path, "traj_path": traj_path}


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _build_dim2_case(tmp: Path, direction: int) -> dict:
    case = synth.case_2d(n_time=28, calendar="proleptic_gregorian",
                         scalars=True, node_velocity=True)
    # Particles placed to hit: outside -> A -> B -> outside, released inside A,
    # released outside field hull, leaving the mesh east (fwd) or west (bwd),
    # and delayed releases across two calendar days.
    seeds = [
        (3.60, 4.30, 0),    # outside region -> enters A, then B (fwd)
        (4.10, 4.80, 0),    # inside A at release
        (4.95, 5.10, 0),    # near A/B edge: short stay in A (fwd)
        (4.995, 5.10, 0),   # release entry + exit + step-end entry in step 0 (fwd, ordinal 2)
        (5.04, 5.10, 0),    # near A/B edge: short stay in B (bwd)
        (5.40, 5.60, 0),    # inside B at release
        (6.86, 5.20, 0),    # inside field hull, leaves mesh east (fwd)
        (3.14, 4.90, 0),    # inside field hull, leaves mesh west (bwd)
        (3.85, 6.20, 2),    # delayed release step 2
        (4.40, 6.10, 4),    # delayed release inside layer 0 A & layer 1
        (5.80, 4.20, 6),    # delayed release
        (6.40, 5.80, 0),    # outside A/B east -> enters B (bwd)
        (5.10, 4.40, 10),   # late release: censored at last age
        (3.40, 3.40, 0),    # outside field hull (lat < 3.625) -> no_field
    ]
    lon, lat, rel = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel.astype(np.int32)
    status = np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32)
    init = make_state(lon, lat).replace(
        release_step=rel, status=status,
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    numerics = NumericsConfig(
        dt=3600.0, integrator="rk2", uv_interp="barycentric",
        temporal_interp=True, output_freq=1,
    )
    f_across, f_along = _write_fields(
        tmp, [3.0, 7.0, 0.25], [3.5, 6.5, 0.25], (4.2, 5.0, 5.8),
    )
    lab_file = _write_layered_labels(tmp / "layered.nc", 3.0, 7.0, step=0.5)
    section: Dict[str, Any] = {
        "variables": ["thetao", "so"],
        "weights": {"quantum": W_QUANTUM},
        "quantities": {
            "u": {"quantum": 2e-3},
            "cross": {"quantum": 0.01, "max": 10.0},
            "along": {"quantum": 0.01, "max": 10.0},
        },
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}},
            "g_src": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}},
            "g_fld": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.5, 6.5, 0.25]}},
        },
        "labels": {
            "layered": {"grid": "g", "file": lab_file, "var": "label"},
            "boxes": {
                "grid": "g",
                "boxes": {
                    "A": [4.0, 5.0, 3.0, 7.0],
                    "B": [5.0, 6.0, 3.0, 7.0],
                },
            },
            "gates": {
                "grid": "g_src",
                "boxes": {
                    "west": [3.0, 4.0, 3.0, 7.0],
                    "east": [6.0, 7.0, 3.0, 7.0],
                },
            },
        },
        "fields": {
            "cross": {"grid": "g_fld", "file": f_across, "var": "f_across"},
            "along": {"grid": "g_fld", "file": f_along, "var": "f_along"},
        },
        "windows": {"d": {"every": "1D"}},
        "age_bins": {
            "a": {"every_days": 0.5, "max_days": 1.0},
            "dur": {"every_days": 2.0 / 24.0, "max_days": 8.0 / 24.0},
            "mom_a": {"every_days": 4.0 / 24.0, "max_days": 16.0 / 24.0},
        },
        "cohorts": {"by": ["release_time"]},
        "items": [
            {
                "name": "reg_layered",
                "type": "regions",
                "labels": "layered",
                "source_labels": "gates",
                "by": ["cohort", "window", "age"],
                "window": "d",
                "age_bins": "a",
                "duration_bins": "dur",
                "first_entries": True,
                "per_particle": True,
                "log": True,
                "log_properties": ["thetao", "so", "u", "v"],
                "weighted": True,
            },
            {
                "name": "reg_aged",
                "type": "regions",
                "labels": "boxes",
                "by": ["window"],
                "window": "d",
                "first_entries": True,
                "first_entry_ages_days": [3.0 / 24.0, 12.0 / 24.0],
                "per_particle": False,
                "log": False,
            },
            {
                "name": "mom_full",
                "type": "age_moments",
                "ages_days": [2.0 / 24.0, 6.0 / 24.0, 12.0 / 24.0, 20.0 / 24.0],
                "by": ["cohort", "field_index"],
                "displacement": True,
                "across": "cross",
                "along": "along",
                "velocity": True,
                "davis": True,
                "weighted": True,
            },
            {
                "name": "mom_bins",
                "type": "age_moments",
                "age_bins": "mom_a",
                "displacement": True,
                "across": "cross",
            },
        ],
    }
    return {
        "case": case, "init": init, "numerics": numerics,
        "n_steps": 26, "direction": direction, "section": section,
        "three_d": False, "weights": _weights(init.n_particles),
    }


def _build_dim3_ref_case(tmp: Path) -> dict:
    from tests._gen_golden_3d import RUN_DT, _init_state

    case = synth.case_3d(n_time=18, calendar="proleptic_gregorian",
                         scalars=True, node_velocity=True)
    # 3-D mesh spans [4.0, 6.0] x [4.0, 6.0], depth 100 m.
    seeds = [
        (4.20, 4.30, 10.0, 0),    # near NaN ref cell in layer 0
        (4.65, 4.65, 15.0, 0),    # inside NaN ref cell in layer 0 -> invalid_vel
        (5.30, 4.65, 15.0, 0),    # layer 0, inside field & valid ref -> n_vel
        (4.95, 5.05, 35.0, 0),    # layer 1, near region boundary -> beyond_vel
        (5.20, 5.40, 45.0, 2),    # delayed release, layer 1
        (5.65, 5.20, 20.0, 0),    # moves east toward mesh edge
        (5.96, 4.80, 15.0, 0),    # leaves mesh east
        (4.10, 4.10, 20.0, 0),    # outside field hull [4.3, 5.7]
        (4.80, 5.30, 75.0, 0),    # depth 75 m -> outside cohort depth edges [0, 60]
        (4.70, 4.90, 30.0, 4),    # delayed release
        (5.10, 4.50, 80.0, 0),    # layer 2 of ref, outside cohort depth
    ]
    lon, lat, z, rel = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel.astype(np.int32)
    init = _init_state(case.mesh, lon, lat, z).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
    )
    numerics = NumericsConfig(
        dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
        w_interp="barycentric", temporal_interp=True, output_freq=1,
    )
    f_across, f_along = _write_fields(
        tmp, [4.3, 5.7, 0.35], [4.3, 5.7, 0.35], (4.6, 5.0, 5.4),
    )
    ref_path = _write_reference_3d(
        tmp / "ref.nc", [4.0, 6.0, 0.5], [4.0, 6.0, 0.5], n_layers=3,
    )
    lab_file = _write_layered_labels(tmp / "layered3d.nc", 4.0, 6.0, step=0.25)
    section: Dict[str, Any] = {
        "variables": ["thetao"],
        "weights": {"quantum": W_QUANTUM},
        "beyond_max": "count",
        "quantities": {
            "dx": {"quantum": 100.0, "max": 6000.0},   # tight max -> exercises beyond_disp & beyond_davis
            "u_eddy": {"max": 0.20},                   # tight eddy max -> exercises RELEASE_BEYOND & beyond_vel
            "cross": {"quantum": 0.01, "max": 10.0},
            "along": {"quantum": 0.01, "max": 10.0},
        },
        "grids": {
            "g": {"lonlat": {"lon": [4.0, 6.0, 0.25], "lat": [4.0, 6.0, 0.25]}},
            "g_ref": {"lonlat": {"lon": [4.0, 6.0, 0.5], "lat": [4.0, 6.0, 0.5]}},
            "g_fld": {"lonlat": {"lon": [4.3, 5.7, 0.35], "lat": [4.3, 5.7, 0.35]}},
        },
        "depth_bins": {"ref_z": [0.0, 25.0, 55.0, 100.0]},
        "labels": {
            "layered": {"grid": "g", "file": lab_file, "var": "label"},
        },
        "fields": {
            "cross": {"grid": "g_fld", "file": f_across, "var": "f_across"},
            "along": {"grid": "g_fld", "file": f_along, "var": "f_along"},
        },
        "references": {
            "eul_mean": {
                "grid": "g_ref", "depth_bins": "ref_z",
                "file": ref_path, "u": "u_mean", "v": "v_mean",
            },
        },
        "windows": {"h": {"every_days": 0.25}},
        "age_bins": {
            "dur": {"every_days": 1.0 / 24.0, "max_days": 4.0 / 24.0},
        },
        "cohorts": {
            "by": ["release_time", "release_depth"],
            "release_depth": {"edges_m": [0.0, 25.0, 60.0]},
        },
        "items": [
            {
                "name": "reg3d",
                "type": "regions",
                "labels": "layered",
                "by": ["cohort", "window"],
                "window": "h",
                "duration_bins": "dur",
                "first_entries": True,
                "per_particle": True,
                "log": True,
                "log_properties": ["thetao", "w"],
                "weighted": True,
            },
            {
                "name": "mom_eddy",
                "type": "age_moments",
                "ages_days": [2.0 / 48.0, 6.0 / 48.0, 12.0 / 48.0, 15.0 / 48.0],
                "by": ["cohort", "field_index"],
                "displacement": True,
                "across": "cross",
                "along": "along",
                "velocity": True,
                "reference": "eul_mean",
                "davis": True,
                "weighted": True,
            },
        ],
    }
    return {
        "case": case, "init": init, "numerics": numerics,
        "n_steps": 16, "direction": +1, "section": section,
        "three_d": True, "weights": _weights(init.n_particles),
    }


def _build_antimeridian_case(tmp: Path) -> dict:
    case = tracks.antimeridian_case(tmp, n_time=10)
    # 1 m/s eastward ~ 0.0325 deg/step at 5 N: particles east of 179.88 cross 180 E.
    seeds = [
        (179.95, 4.95, 0),
        (179.92, 5.00, 0),
        (179.88, 5.05, 0),
        (-179.95, 5.00, 0),
        (179.96, 4.90, 2),
        (179.75, 5.02, 0),
    ]
    lon, lat, rel = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel.astype(np.int32)
    status = np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32)
    init = make_state(lon, lat).replace(
        release_step=rel, status=status,
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    numerics = NumericsConfig(
        dt=3600.0, integrator="rk2", temporal_interp=True, output_freq=1,
    )
    f_across, _ = _write_fields(
        tmp, [179.0, 181.0, 0.25], [4.0, 6.0, 0.25], (4.8, 5.0, 5.2),
        nan_corner=False,
    )
    section: Dict[str, Any] = {
        "quantities": {
            "cross": {"quantum": 0.01, "max": 10.0},
        },
        "grids": {
            "g_am": {"lonlat": {"lon": [179.0, 181.0, 0.25], "lat": [4.0, 6.0, 0.25]}},
        },
        "labels": {
            "seam": {
                "grid": "g_am",
                "boxes": {
                    "west_seam": [179.5, 180.0, 4.0, 6.0],
                    "east_seam": [180.0, 180.5, 4.0, 6.0],
                },
            },
        },
        "fields": {
            "cross": {"grid": "g_am", "file": f_across, "var": "f_across"},
        },
        "age_bins": {
            "dur": {"every_days": 1.0 / 24.0, "max_days": 6.0 / 24.0},
        },
        "items": [
            {
                "name": "reg_seam",
                "type": "regions",
                "labels": "seam",
                "duration_bins": "dur",
                "first_entries": True,
                "per_particle": True,
                "log": True,
                "log_properties": ["u", "v"],
            },
            {
                "name": "mom_seam",
                "type": "age_moments",
                "ages_days": [1.0 / 24.0, 3.0 / 24.0, 6.0 / 24.0],
                "by": ["field_index"],
                "displacement": True,
                "across": "cross",
                "velocity": True,
                "davis": True,
            },
        ],
    }
    return {
        "case": case, "init": init, "numerics": numerics,
        "n_steps": 8, "direction": +1, "section": section,
        "three_d": False, "weights": None,
    }


def _build_dim3_bwd_beaching_case(tmp: Path) -> dict:
    from tests._gen_golden_3d import RUN_DT, _init_state

    def depth(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d

    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0] * 4
    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth,
                         calendar="proleptic_gregorian",
                         scalars=True, node_velocity=True)
    # 3-D mesh [4, 6] x [4, 6]; backward flow moves particles west (dx < 0).
    seeds = [
        (5.55, 4.70, 0.2, 0),     # hits shallow strip at 5.5, beaches and resuspends
        (5.52, 5.00, 0.5, 0),     # hits shallow strip immediately
        (5.60, 5.30, 0.4, 2),     # delayed release heading onto strip
        (5.48, 4.85, 0.3, 4),     # delayed release on strip
        (4.06, 4.50, 10.0, 0),    # inside field hull and layer 1, leaves mesh west -> OUTSIDE
        (4.08, 4.90, 15.0, 2),    # inside field hull and layer 1, leaves mesh west -> OUTSIDE
        (5.20, 4.80, 20.0, 0),    # crosses regions west
        (5.05, 5.20, 35.0, 6),    # delayed release inside region
        (4.80, 5.40, 70.0, 0),    # outside cohort depth edges
        (5.85, 4.20, 15.0, 10),   # late release, outside field hull, censored at last age
    ]
    lon, lat, z, rel = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel.astype(np.int32)
    init = _init_state(case.mesh, lon, lat, z).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
    )
    beach = BeachingConfig(
        enabled=True, criteria=["depth", "stochastic"], depth_min=0.3, use_eta=True,
        t_beach=3600.0, resuspension="auto_or_stochastic", t_resuspend=3600.0,
        min_wet_steps=1, seed=4242,
    )
    numerics = NumericsConfig(
        dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
        w_interp="barycentric", temporal_interp=True, beaching=beach,
        output_freq=1,
    )
    f_across, _ = _write_fields(
        tmp, [3.75, 5.75, 0.25], [4.25, 5.75, 0.25], (4.6, 5.0, 5.4),
    )
    lab_file = _write_layered_labels(tmp / "layered_beach.nc", 4.0, 6.0, step=0.25)
    section: Dict[str, Any] = {
        "variables": ["thetao"],
        "weights": {"quantum": W_QUANTUM},
        "quantities": {
            "cross": {"quantum": 0.01, "max": 10.0},
        },
        "grids": {
            "g": {"lonlat": {"lon": [4.0, 6.0, 0.25], "lat": [4.0, 6.0, 0.25]}},
            "g_fld": {"lonlat": {"lon": [3.75, 5.75, 0.25], "lat": [4.25, 5.75, 0.25]}},
        },
        "labels": {
            "layered": {"grid": "g", "file": lab_file, "var": "label"},
        },
        "fields": {
            "cross": {"grid": "g_fld", "file": f_across, "var": "f_across"},
        },
        "windows": {"d": {"every": "1D"}},
        "age_bins": {
            "a": {"every_days": 0.25, "max_days": 0.5},
            "dur": {"every_days": 1.0 / 24.0, "max_days": 6.0 / 24.0},
        },
        "cohorts": {
            "by": ["release_time", "release_depth"],
            "release_depth": {"edges_m": [0.0, 25.0, 60.0]},
        },
        "items": [
            {
                "name": "reg_beach",
                "type": "regions",
                "labels": "layered",
                "by": ["cohort", "window", "age"],
                "window": "d",
                "age_bins": "a",
                "duration_bins": "dur",
                "first_entries": True,
                "per_particle": True,
                "log": True,
                "log_properties": ["thetao", "u"],
                "weighted": True,
            },
            {
                "name": "mom_beach",
                "type": "age_moments",
                "ages_days": [2.0 / 48.0, 6.0 / 48.0, 14.0 / 48.0, 22.0 / 48.0],
                "by": ["cohort", "field_index"],
                "displacement": True,
                "across": "cross",
                "velocity": True,
                "davis": True,
                "weighted": True,
            },
        ],
    }
    return {
        "case": case, "init": init, "numerics": numerics,
        "n_steps": 28, "direction": -1, "section": section,
        "three_d": True, "weights": _weights(init.n_particles),
    }


def _build_case(case_spec: dict, tmp: Path) -> dict:
    if case_spec.get("antimeridian"):
        return _build_antimeridian_case(tmp)
    if case_spec["dim"] == 2:
        return _build_dim2_case(tmp, case_spec["direction"])
    if case_spec.get("reference"):
        return _build_dim3_ref_case(tmp)
    return _build_dim3_bwd_beaching_case(tmp)


# ---------------------------------------------------------------------------
# Parametrised oracle tests
# ---------------------------------------------------------------------------

CASES = [
    pytest.param(dict(dim=2, direction=+1), id="dim2_fwd"),
    pytest.param(dict(dim=2, direction=-1), id="dim2_bwd"),
    pytest.param(dict(dim=3, direction=+1, reference=True), id="dim3_fwd_ref"),
    pytest.param(dict(dim=2, direction=+1, antimeridian=True), id="dim2_fwd_antimeridian"),
    pytest.param(dict(dim=3, direction=-1, delayed=True, beaching=True), id="dim3_bwd_delayed_beaching"),
]


@pytest.mark.parametrize("case", CASES)
def test_store_equals_the_oracle(case, tmp_path):
    """Store dense arrays, coordinates, tables and canonical rows equal the
    every-step oracle: integers and (g, frac) exactly; floats bit for bit."""
    built = _build_case(case, tmp_path)
    res = _run_and_compare(
        tmp=tmp_path,
        case=built["case"],
        init=built["init"],
        numerics=built["numerics"],
        n_steps=built["n_steps"],
        direction=built["direction"],
        section=built["section"],
        three_d=built["three_d"],
        particle_weights=built["weights"],
    )
    gen = res["store"]["gen"]
    steps = res["steps"]

    # Non-vacuity preconditions per case.
    if case.get("antimeridian"):
        dlon = steps["lon1"] - steps["lon0"]
        crossed = ((steps["status0"] == ALIVE) & (steps["status1"] == ALIVE)
                   & (dlon < -180.0))
        assert crossed.any(), "antimeridian case must cross 180 deg"
        assert int(gen["dense"]["reg_seam"]["entries"][0].sum()) > 0
        assert int(gen["dense"]["mom_seam"]["n_disp"][0].sum()) > 0
        assert int(gen["dense"]["mom_seam"]["n_davis"][0].sum()) > 0
    elif case["dim"] == 2:
        assert int(gen["dense"]["reg_layered"]["entries"][0].sum()) > 0
        assert int(gen["dense"]["reg_layered"]["exits"][0].sum()) > 0
        assert int(gen["dense"]["reg_layered"]["stays"][0].sum()) > 0
        assert int(gen["dense"]["reg_aged"]["first_entries"][0].sum()) > 0
        assert int(gen["dense"]["mom_full"]["n_disp"][0].sum()) > 0
        assert int(gen["dense"]["mom_full"]["n_field"][0].sum()) > 0
        assert int(gen["dense"]["mom_full"]["n_davis"][0].sum()) > 0
        assert int(gen["dense"]["mom_full"]["no_field"][0].sum()) > 0
        assert int(gen["dense"]["mom_full"]["ended"][0][:, 1].sum()) > 0
        if case["direction"] > 0:
            assert int(res["store"]["rows"]["reg_layered"]["ordinal"].max()) >= 2
    elif case.get("reference"):
        assert int(gen["dense"]["reg3d"]["entries"][0].sum()) > 0
        assert int(gen["dense"]["mom_eddy"]["n_vel"][0].sum()) > 0
        assert int(gen["dense"]["mom_eddy"]["invalid_vel"][0].sum()) > 0
        assert int(gen["dense"]["mom_eddy"]["beyond_vel"][0].sum()) > 0
        assert int(gen["dense"]["mom_eddy"]["beyond_disp"][0].sum()) > 0
        assert int(gen["dense"]["mom_eddy"]["no_cohort"][0].sum()) > 0
        assert int(gen["dense"]["mom_eddy"]["no_field"][0].sum()) > 0
    else:
        # 3-D backward delayed + beaching
        exits = gen["dense"]["reg_beach"]["exits"][0]
        entries = gen["dense"]["reg_beach"]["entries"][0]
        assert int(exits[:, 1].sum()) > 0, "expected beaching exits"
        assert int(exits[:, 2].sum()) > 0, "expected outside exits"
        assert int(entries[:, -1].sum()) > 0, "expected resuspended entries"
        ended = gen["dense"]["mom_beach"]["ended"][0]
        assert int(ended[:, 0].sum()) > 0 and int(ended[:, 1].sum()) > 0

    assert_store_equals_oracle(res["store"], res["oracle"])


# ---------------------------------------------------------------------------
# Cross-item and internal identities
# ---------------------------------------------------------------------------

def test_identities(tmp_path):
    """Exact identities on both the store and the oracle:

    1. ``sum_p steps_inside[p, R] == counts["count"][layer, label]``;
    2. ``entries_total[R] - exits_total[R] == open_stays[R]``;
    3. Per age and block of ``age_moments``:
       ``n + invalid + beyond + ended + no_cohort + no_field == reached``.
    """
    case = synth.case_2d(n_time=24, calendar="proleptic_gregorian",
                         scalars=True, node_velocity=True)
    # Add a dry strip at lon == 5.5 so beaching + resuspension occur.
    strip = (case.mesh.nodes_lon == 5.5) & (case.mesh.nodes_lat >= 4.5) & (case.mesh.nodes_lat <= 5.5)
    case.mesh.depth[strip] = 1.0
    eta = np.zeros(24)
    eta[4:8] = -0.9
    ds = case.ds.copy(deep=True)
    ds["ssh"][:] = eta[:, None]
    case = dataclasses.replace(case, ds=ds, mode=dataclasses.replace(case.mode, var_eta="ssh"))

    seeds = [
        (3.65, 4.40, 0),
        (4.15, 4.70, 0),
        (4.92, 5.10, 0),
        (5.38, 4.80, 0),    # hits shallow strip
        (5.42, 5.10, 2),    # hits shallow strip (delayed)
        (6.88, 5.20, 0),    # leaves mesh east
        (3.15, 4.80, 0),    # outside field hull -> no_field
        (4.50, 3.30, 0),    # outside cohort release_label box -> no_cohort
        (4.30, 6.20, 6),    # late release -> right-censored at last age
        (5.10, 5.80, 12),   # very late release -> right-censored at last two ages
    ]
    lon, lat, rel = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel.astype(np.int32)
    status = np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32)
    init = make_state(lon, lat).replace(
        release_step=rel, status=status,
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    beach = BeachingConfig(
        enabled=True, criteria=["depth"], depth_min=0.3, use_eta=True,
        resuspension="auto", min_wet_steps=1,
    )
    numerics = NumericsConfig(
        dt=3600.0, integrator="rk2", uv_interp="barycentric",
        temporal_interp=True, beaching=beach, output_freq=1,
    )
    n_steps = 20
    lab_file = _write_layered_labels(tmp_path / "id_lab.nc", 3.0, 7.0, step=0.5)
    f_across, f_along = _write_fields(
        tmp_path, [3.5, 6.5, 0.5], [3.5, 6.5, 0.5], (4.2, 5.0, 5.8),
    )
    ages_steps = [2, 6, 12, 18]
    ages_days = [s / 24.0 for s in ages_steps]

    section: Dict[str, Any] = {
        "variables": ["thetao"],
        "beyond_max": "count",
        "quantities": {
            "dx": {"quantum": 100.0, "max": 12000.0},
            "cross": {"quantum": 0.01, "max": 10.0},
            "along": {"quantum": 0.01, "max": 10.0},
        },
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}},
            "g_fld": {"lonlat": {"lon": [3.5, 6.5, 0.5], "lat": [3.5, 6.5, 0.5]}},
        },
        "labels": {
            "layered": {"grid": "g", "file": lab_file, "var": "label"},
            "rel_band": {"grid": "g", "boxes": {"north": [3.0, 7.0, 4.0, 7.0]}},
        },
        "fields": {
            "cross": {"grid": "g_fld", "file": f_across, "var": "f_across"},
            "along": {"grid": "g_fld", "file": f_along, "var": "f_along"},
        },
        "windows": {"d": {"every": "1D"}},
        "age_bins": {
            "a": {"every_days": 0.25, "max_days": 0.5},
            "dur": {"every_days": 2.0 / 24.0, "max_days": 8.0 / 24.0},
        },
        "cohorts": {
            "by": ["release_time", "release_label"],
            "release_label": {"labels": "rel_band"},
        },
        "items": [
            {"name": "cnt", "type": "counts", "labels": "layered", "by": ["label"]},
            {
                "name": "reg",
                "type": "regions",
                "labels": "layered",
                "by": ["cohort", "window", "age"],
                "window": "d",
                "age_bins": "a",
                "duration_bins": "dur",
                "first_entries": True,
                "per_particle": True,
            },
            {
                "name": "mom",
                "type": "age_moments",
                "ages_days": ages_days,
                "by": ["cohort", "field_index"],
                "displacement": True,
                "across": "cross",
                "along": "along",
                "velocity": True,
                "davis": True,
            },
        ],
    }

    res = _run_and_compare(
        tmp=tmp_path, case=case, init=init, numerics=numerics,
        n_steps=n_steps, direction=+1, section=section, three_d=False,
    )
    assert_store_equals_oracle(res["store"], res["oracle"])

    r_all = np.maximum(rel.astype(np.int64), 0)
    reached = np.array([int(np.count_nonzero((r_all + s - 1) <= n_steps - 1))
                        for s in ages_steps], dtype=np.int64)
    assert reached[-1] < init.n_particles

    gen, orc = res["store"]["gen"], res["oracle"]
    for label, src in (("run", gen), ("oracle", orc)):
        # 1. sum_p steps_inside == counts["count"] per (layer, label)
        cnt_arr = src["dense"]["cnt"]["count"][0]
        n_layers, n_labels = cnt_arr.shape
        tab = src["tables"]["reg"]
        steps_inside = tab["steps_inside"][0] if label == "run" else tab["steps_inside"]
        want_counts = cnt_arr.reshape(n_layers * n_labels)
        assert steps_inside.sum(axis=0).tolist() == want_counts.tolist(), label
        assert int(want_counts.sum()) > 0, label

        # 2. entries - exits == open_stays per region
        entries = src["dense"]["reg"]["entries"][0]
        entries_out = src["dense"]["reg"]["entries_outside"][0]
        exits = src["dense"]["reg"]["exits"][0]
        exits_out = src["dense"]["reg"]["exits_outside"][0]
        tot_ent = entries.sum(axis=tuple(range(1, entries.ndim))) + entries_out
        tot_ext = exits.sum(axis=tuple(range(1, exits.ndim))) + exits_out
        open_reg = tab["open_region"][0] if label == "run" else tab["open_region"]
        open_stays = np.zeros(n_layers * n_labels, dtype=np.int64)
        for l_idx in range(n_layers):
            for v in range(n_labels):
                open_stays[l_idx * n_labels + v] = int(np.count_nonzero(open_reg[:, l_idx] == v))
        assert (tot_ent - tot_ext).tolist() == open_stays.tolist(), label
        assert int(open_stays.sum()) > 0, label

        # 3. age_moments denominator identity per age and block
        mom = src["dense"]["mom"]
        ended = mom["ended"][0]
        ended_age = ended.sum(axis=tuple(range(1, ended.ndim)))
        no_cohort = mom["no_cohort"][0]
        no_field = mom["no_field"][0]
        assert int(ended_age.sum()) > 0, label
        assert int(no_cohort.sum()) > 0, label
        assert int(no_field.sum()) > 0, label
        assert int(mom["beyond_disp"][0].sum()) > 0, label
        for block in ("disp", "field", "vel", "davis"):
            n_b = mom[f"n_{block}"][0]
            inv_b = mom[f"invalid_{block}"][0]
            bey_b = mom[f"beyond_{block}"][0]
            tail = tuple(range(1, n_b.ndim))
            total = n_b.sum(axis=tail) + inv_b.sum(axis=tail) + bey_b.sum(axis=tail) + ended_age + no_cohort + no_field
            assert total.tolist() == reached.tolist(), (label, block, total.tolist(), reached.tolist())


# ---------------------------------------------------------------------------
# Discrimination: a perturbed store is rejected and the array is named
# ---------------------------------------------------------------------------

def test_oracle_rejects_a_wrong_store(tmp_path):
    """Changing one count, sum, table cell or row entry in a copy of the store
    makes the comparison fail and name the changed array or column."""
    built = _build_dim2_case(tmp_path, +1)
    res = _run_and_compare(
        tmp=tmp_path,
        case=built["case"],
        init=built["init"],
        numerics=built["numerics"],
        n_steps=built["n_steps"],
        direction=built["direction"],
        section=built["section"],
        three_d=built["three_d"],
        particle_weights=built["weights"],
    )
    assert_store_equals_oracle(res["store"], res["oracle"])

    # 1. Perturb one dense count of a regions item
    bad_reg = copy.deepcopy(res["store"])
    arr, dims = bad_reg["gen"]["dense"]["reg_layered"]["entries"]
    arr = arr.copy()
    arr.ravel()[0] += 1
    bad_reg["gen"]["dense"]["reg_layered"]["entries"] = (arr, dims)
    with pytest.raises(AssertionError, match=r"reg_layered\.entries"):
        assert_store_equals_oracle(bad_reg, res["oracle"])

    # 2. Perturb one sum of an age_moments item
    bad_mom = copy.deepcopy(res["store"])
    arr, dims = bad_mom["gen"]["dense"]["mom_full"]["sum_dx"]
    arr = arr.copy()
    arr.ravel()[0] += 1
    bad_mom["gen"]["dense"]["mom_full"]["sum_dx"] = (arr, dims)
    with pytest.raises(AssertionError, match=r"mom_full\.sum_dx"):
        assert_store_equals_oracle(bad_mom, res["oracle"])

    # 3. Perturb one table entry of a regions item
    bad_tab = copy.deepcopy(res["store"])
    arr, dims = bad_tab["gen"]["tables"]["reg_layered"]["first_entry_n"]
    arr = arr.copy()
    arr.ravel()[0] += 1
    bad_tab["gen"]["tables"]["reg_layered"]["first_entry_n"] = (arr, dims)
    with pytest.raises(AssertionError, match=r"reg_layered\.first_entry_n"):
        assert_store_equals_oracle(bad_tab, res["oracle"])

    # 4. Perturb one row value of a regions item
    bad_row = copy.deepcopy(res["store"])
    col = bad_row["rows"]["reg_layered"]["prop_thetao"].copy()
    assert col.size > 0
    col[0] += 1e-6
    bad_row["rows"]["reg_layered"]["prop_thetao"] = col
    with pytest.raises(AssertionError, match=r"reg_layered\.prop_thetao"):
        assert_store_equals_oracle(bad_row, res["oracle"])
