"""Every-step NumPy oracle checks for per-particle tables, end record, hash classes and budget.

Each scenario runs the tracker once at ``output_freq: 1`` with a statistics set
and a sampler dump, then recomputes every dense array, coordinate, table and
row stream from the trajectory records, the label/field/groups files and the
sampler dump via :func:`tests._stats_oracle.oracle`.

* Unrotated cases (2-D forward, 3-D forward, 3-D backward delayed with beaching
  and resuspension, and a 3-D lattice case with exact ties and contact depths
  equal to the limit): integers match exactly and float columns match bit for
  bit.
* Rotated 3-D case: every step end is checked to lie at least ``1e-2`` deg from
  every label and grid edge, and every extremum's two smallest and two largest
  samples per particle are checked to differ by more than ``1e-6``; integers,
  step indices (``min_n_*``, ``max_n_*``, ``*_contact_n``, ``end_n``,
  ``release_n``) and ``exposure_s`` match exactly, ``path_m``, ``path_vertical_m``
  and positions match to ``1e-9`` relative, and extrema of fields and sampled
  quantities match to ``1e-9``.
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

#: Weight quantum used in weighted oracle items.
W_QUANTUM = 0.25

#: Rotated 3-D case: geographic linear scalar coefficients
#: ``a0 + a_lon*(lon - 5) + a_lat*(lat - 5) + a_z*z + a_t*t``.
ROT_THETAO = (10.0, 0.4, 0.5, -0.01, 5.0e-5)
ROT_SO = (34.0, 0.5, 0.4, 0.0, 1.0e-4)


# ---------------------------------------------------------------------------
# Synthetic input files (fields, labels, groups)
# ---------------------------------------------------------------------------

def _weights(n: int) -> np.ndarray:
    """Signed weights with a zero entry and a half-quantum tie at index 1."""
    k = ((5 * np.arange(n)) % 11 - 3).astype(np.float64)
    w = W_QUANTUM * k - 0.25 * W_QUANTUM * np.sign(k)
    if n > 1:
        w[1] = W_QUANTUM * k[1] + 0.5 * W_QUANTUM
    if n > 4:
        w[4] = 0.0
    return w


def _write_groups(path: Path, values: np.ndarray) -> str:
    """Write a per-particle NetCDF groups file for ``0 .. N - 1``."""
    arr = np.asarray(values, dtype=np.int32)
    distinct = np.unique(arr).astype(np.int32)
    xr.Dataset(
        {
            "particle": ("row", np.arange(arr.size, dtype=np.int64)),
            "grp": ("row", arr),
        },
        attrs={"group_values": distinct},
    ).to_netcdf(path)
    return str(path)


def _write_layered_labels(path: Path, x0: float, x1: float, *, step: float = 0.5) -> str:
    """Two label layers on ``[x0, x1]``: layer 0 splits west/east (0/1),
    layer 1 splits south/north (0/1) with an unlabelled corner (-1)."""
    n = int(round((x1 - x0) / step))
    centres = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    lon, lat = np.meshgrid(centres, centres)
    mid = 0.5 * (x0 + x1)
    layer0 = np.where(lon < mid, 0, 1).astype(np.int32)
    layer1 = np.where(lat < mid, 0, 1).astype(np.int32)
    layer1[(lon < x0 + 0.25 * (x1 - x0)) & (lat > mid)] = -1
    xr.Dataset(
        {"label": (("layer", "lat", "lon"), np.stack([layer0, layer1]))},
        coords={"lon": centres, "lat": centres},
    ).to_netcdf(path)
    return str(path)


def _write_single_entry_field(
    path: Path, x0: float, x1: float, *,
    step: float = 0.25, mode: str = "smooth",
) -> str:
    """Write a 2-D single-entry lon-lat field ``(lat, lon)`` on ``[x0, x1]``.

    ``mode`` is ``"smooth"`` (non-monotonic with one NaN patch), ``"linear"``
    (strictly monotonic in lon and lat, no NaN, for the rotated case), or
    ``"lattice"`` (piecewise-constant integer plateaus so repeated extrema occur).
    """
    n = int(round((x1 - x0) / step))
    lon_c = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    lat_c = x0 + 0.5 * step + step * np.arange(n, dtype=np.float64)
    gx, gy = np.meshgrid(lon_c, lat_c)
    mid = 0.5 * (x0 + x1)
    if mode == "linear":
        data = (2.0 * (gx - x0) + 1.5 * (gy - x0)).astype(np.float64)
    elif mode == "lattice":
        # Four wide longitude strips of exact integer plateaus: 1.0, 3.0, 1.0, 3.0
        # so bilinear interpolation inside each strip produces exact integer ties.
        data = np.full(gx.shape, 2.0, dtype=np.float64)
        span = x1 - x0
        data[gx < x0 + 0.30 * span] = 1.0
        data[(gx >= x0 + 0.30 * span) & (gx < x0 + 0.55 * span)] = 3.0
        data[(gx >= x0 + 0.55 * span) & (gx < x0 + 0.78 * span)] = 1.0
        data[gx >= x0 + 0.78 * span] = 3.0
    else:
        data = (
            1.5 * np.sin(2.0 * np.pi * (gx - x0) / (0.6 * (x1 - x0)))
            + 0.4 * (gy - mid)
        ).astype(np.float64)
        # One NaN cell in the upper-west quadrant so NaN skipping is exercised.
        data[max(n - 2, 0), min(1, n - 1)] = np.nan
    xr.Dataset(
        {"val": (("lat", "lon"), data)},
        coords={"lon": lon_c, "lat": lat_c},
    ).to_netcdf(path)
    return str(path)


# ---------------------------------------------------------------------------
# Store reader & comparisons
# ---------------------------------------------------------------------------

def _store_view(path: Path, *, verify: bool = True) -> dict:
    """Latest generation, all canonical streams and tables of a store."""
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


def _assert_table_column_exact(got: np.ndarray, want: np.ndarray,
                               item: str, col: str) -> None:
    """Bit-identical table column check whose failure names the item, column
    and first differing particle."""
    got = np.asarray(got)
    want = np.asarray(want)
    if want.dtype.kind in "US":
        if got.astype(str).tolist() != want.astype(str).tolist():
            raise AssertionError(
                f"tables {item}.{col}: string mismatch got={got.tolist()!r} want={want.tolist()!r}"
            )
        return
    if got.dtype != want.dtype:
        raise AssertionError(f"tables {item}.{col}: dtype {got.dtype} != {want.dtype}")
    if got.shape != want.shape:
        raise AssertionError(f"tables {item}.{col}: shape {got.shape} != {want.shape}")
    if got.tobytes() == want.tobytes():
        return
    # Locate the first differing element (value mismatch or bit-pattern mismatch).
    if want.dtype.kind == "f":
        both_nan = np.isnan(got) & np.isnan(want)
        val_bad = (~both_nan) & (got != want)
    else:
        val_bad = got != want
    if np.any(val_bad):
        idx = tuple(int(j) for j in np.argwhere(val_bad)[0])
        raise AssertionError(
            f"tables {item}.{col} particle {idx[0]} (index {idx}): "
            f"got {got[idx].item()!r} != want {want[idx].item()!r}"
        )
    fa = np.ascontiguousarray(got).reshape(-1)
    fb = np.ascontiguousarray(want).reshape(-1)
    ua = fa.view(np.uint8).reshape(got.size, -1)
    ub = fb.view(np.uint8).reshape(want.size, -1)
    bad = np.flatnonzero((ua != ub).any(axis=1))
    i = int(bad[0])
    idx = tuple(int(j) for j in np.unravel_index(i, got.shape))
    raise AssertionError(
        f"tables {item}.{col} particle {idx[0]} (index {idx}): "
        f"bit mismatch {fa[i].item()!r} (0x{ua[i][::-1].tobytes().hex()}) vs "
        f"{fb[i].item()!r} (0x{ub[i][::-1].tobytes().hex()})"
    )


def _assert_table_column_close(got: np.ndarray, want: np.ndarray,
                               item: str, col: str, *,
                               rtol: float, atol: float) -> None:
    """Tolerance check for rotated-frame float table columns naming item,
    column and first differing particle."""
    got = np.asarray(got, dtype=np.float64)
    want = np.asarray(want, dtype=np.float64)
    if got.shape != want.shape:
        raise AssertionError(f"tables {item}.{col}: shape {got.shape} != {want.shape}")
    both_nan = np.isnan(got) & np.isnan(want)
    one_nan = np.isnan(got) ^ np.isnan(want)
    if np.any(one_nan):
        idx = tuple(int(j) for j in np.argwhere(one_nan)[0])
        raise AssertionError(
            f"tables {item}.{col} particle {idx[0]} (index {idx}): "
            f"NaN mismatch got={got[idx].item()!r} want={want[idx].item()!r}"
        )
    diff = np.where(both_nan, 0.0, np.abs(got - want))
    lim = atol + rtol * np.where(both_nan, 0.0, np.abs(want))
    bad = diff > lim
    if np.any(bad):
        idx = tuple(int(j) for j in np.argwhere(bad)[0])
        raise AssertionError(
            f"tables {item}.{col} particle {idx[0]} (index {idx}): "
            f"got {got[idx].item()!r} != want {want[idx].item()!r} "
            f"(diff={diff[idx].item():.3e} > tol={lim[idx].item():.3e})"
        )


def _rotated_table_tols(col: str) -> Optional[Tuple[float, float]]:
    """``(rtol, atol)`` for rotated-frame table float columns; ``None`` means exact."""
    if col in ("path_m", "path_vertical_m", "lon", "lat", "z",
               "end_lon", "end_lat", "end_z",
               "release_lon", "release_lat", "release_z"):
        return (1e-9, 0.0)
    if col.startswith("min_") or col.startswith("max_"):
        return (1e-9, 1e-9)
    # exposure_s, decay_per_day, ages_days stay exact
    return None


def assert_store_equals_oracle(view: dict, orc: dict, *, rotated: bool = False) -> None:
    """Compare every dense array, coordinate, table and row stream of a store
    against the oracle."""
    gen = view["gen"]
    # Table-only items (along_path) have no dense arrays.
    gen_dense_nonempty = {k: v for k, v in gen["dense"].items() if v}
    orc_dense_nonempty = {k: v for k, v in orc["dense"].items() if v}
    assert sorted(gen_dense_nonempty) == sorted(orc_dense_nonempty)
    for item, arrays in orc_dense_nonempty.items():
        assert sorted(gen_dense_nonempty[item]) == sorted(arrays), item
        for name, (want, dims) in arrays.items():
            got, got_dims = gen_dense_nonempty[item][name]
            assert tuple(got_dims) == tuple(dims), (item, name, got_dims, dims)
            assert_bitwise(got, want, f"{item}.{name}")
        assert sorted(gen["coords"][item]) == sorted(orc["coords"][item]), item
        for name, want in orc["coords"][item].items():
            _same_values(gen["coords"][item][name][0], want, f"{item}.{name}")

    assert sorted(gen["tables"]) == sorted(orc["tables"])
    for item, cols in orc["tables"].items():
        assert sorted(gen["tables"][item]) == sorted(cols), item
        for col, want in cols.items():
            got = gen["tables"][item][col][0]
            tols = _rotated_table_tols(col) if (rotated and np.asarray(want).dtype.kind == "f") else None
            if tols is not None:
                _assert_table_column_close(got, want, item, col, rtol=tols[0], atol=tols[1])
            else:
                _assert_table_column_exact(got, want, item, col)

    assert sorted(view["rows"]) == sorted(orc["rows"])
    for sid, cols in orc["rows"].items():
        assert list(view["rows"][sid]) == list(cols), sid
        for name, want in cols.items():
            got = view["rows"][sid][name]
            if rotated and np.asarray(want).dtype.kind == "f":
                atol = 1e-6 if name in ("frac", "at_frac") else 1e-9
                np.testing.assert_allclose(
                    got, want, rtol=0.0, atol=atol, equal_nan=True,
                    err_msg=f"rows {sid}.{name}",
                )
            else:
                assert_bitwise(got, want, f"rows {sid}.{name}")


# ---------------------------------------------------------------------------
# Case builders
# ---------------------------------------------------------------------------

def _build_dim2_fwd_case(tmp: Path) -> dict:
    case = synth.case_2d(n_time=24, calendar="proleptic_gregorian",
                         scalars=True, node_velocity=True)
    # Add a shallow strip at lon == 5.5 that dries briefly so beaching & resuspension happen.
    strip = (case.mesh.nodes_lon == 5.5) & (case.mesh.nodes_lat >= 4.5) & (case.mesh.nodes_lat <= 5.5)
    case.mesh.depth[strip] = 1.0
    eta = np.zeros(24)
    eta[4:8] = -0.9
    eta[14:18] = -0.9
    ds = case.ds.copy(deep=True)
    ds["ssh"][:] = eta[:, None]
    # One NaN node for thetao so NaN skipping in extrema is exercised.
    nan_node = int(np.flatnonzero((case.mesh.nodes_lon == 4.0) & (case.mesh.nodes_lat == 6.0))[0])
    ds["thetao"][:, nan_node] = np.nan
    case = dataclasses.replace(case, ds=ds, mode=dataclasses.replace(case.mode, var_eta="ssh"))

    # (lon, lat, release_step, group_val)
    seeds = [
        (3.85, 4.30, 0, 10),     # moves east across box A -> B
        (4.20, 4.70, 0, 20),     # inside box A at release
        (4.95, 5.10, 2, 10),     # delayed release near A/B edge
        (5.42, 4.75, 0, 20),     # hits dry strip -> beaches & resuspends
        (5.45, 5.05, 2, 10),     # delayed release onto dry strip
        (6.90, 5.20, 0, 20),     # exits mesh east -> OUTSIDE
        (4.02, 5.98, 0, 10),     # starts near NaN thetao node
        (3.55, 6.45, 0, 20),     # crosses field NaN patch
        (4.50, 3.35, 0, 10),     # outside cohort release_label box -> no_cohort
        (4.70, 4.40, 12, 20),    # late release -> censored at last snapshot age
        (5.10, 4.90, 25, 10),    # never released within 16 steps
        (4.40, 5.40, 0, 20),     # crosses meridian line
        (5.44, 5.10, 12, 10),    # beaches during second dry window and stays beached
    ]
    lon, lat, rel_f, grp_f = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    rel = rel_f.astype(np.int32)
    groups = grp_f.astype(np.int32)
    init = make_state(lon, lat).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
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
    n_steps = 16
    lab_file = _write_layered_labels(tmp / "layered_2d.nc", 3.0, 7.0, step=0.5)
    fld_file = _write_single_entry_field(tmp / "field_2d.nc", 3.0, 7.0, step=0.25, mode="smooth")
    grp_file = _write_groups(tmp / "groups_2d.nc", groups)

    section: Dict[str, Any] = {
        "classes": {"count": 4, "seed": 20261203},
        "end_record": True,
        "groups": {"file": grp_file, "var": "grp"},
        "variables": ["thetao", "so"],
        "weights": {"quantum": W_QUANTUM},
        "quantities": {
            "thetao": {"quantum": 0.01, "max": 50.0},
            "so": {"quantum": 0.01, "max": 50.0},
            "f_ext": {"quantum": 0.01, "max": 20.0},
        },
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}},
            "gf": {"lonlat": {"lon": [3.0, 7.0, 0.25], "lat": [3.0, 7.0, 0.25]}},
        },
        "labels": {
            "layered": {"grid": "g", "file": lab_file, "var": "label"},
            "boxes": {
                "grid": "g",
                "boxes": {
                    "west": [3.5, 5.0, 3.5, 6.5],
                    "east": [5.0, 6.5, 3.5, 6.5],
                },
            },
            "rel_band": {"grid": "g", "boxes": {"main": [3.0, 7.0, 4.0, 7.0]}},
        },
        "fields": {
            "f_ext": {"grid": "gf", "file": fld_file, "var": "val"},
        },
        "windows": {"h": {"every_days": 0.25}},
        "age_bins": {"a": {"every_days": 0.25, "max_days": 1.0}},
        "cohorts": {
            "by": ["release_time", "release_label"],
            "release_label": {"labels": "rel_band"},
        },
        "items": [
            {
                "name": "counts_cls",
                "type": "counts",
                "labels": "layered",
                "by": ["label", "class"],
                "weighted": True,
            },
            {
                "name": "fail_cls",
                "type": "failures",
                "window": "h",
                "by": ["window", "class"],
            },
            {
                "name": "budget_main",
                "type": "budget",
                "window": "h",
                "by": ["window", "cohort", "group", "class"],
                "weighted": True,
            },
            {
                "name": "budget_ev",
                "type": "budget",
                "window": "h",
                "by": ["cohort", "window"],
                "every_steps": 2,
            },
            {
                "name": "snap_pos",
                "type": "snapshots",
                "labels": "layered",
                "by": ["cohort", "class", "group", "label"],
                "ages_days": [2.0 / 24.0, 6.0 / 24.0, 14.0 / 24.0],
                "per_particle": True,
                "weighted": True,
            },
            {
                "name": "cross_cls",
                "type": "crossings",
                "by": ["line", "direction", "class"],
                "max_piece_km": 1000.0,
                "lines": {"inline": [{"name": "m45", "coords": [[4.5, 3.5], [4.5, 6.5]]}]},
            },
            {
                "name": "sums_cls",
                "type": "sums",
                "labels": "boxes",
                "by": ["label", "class"],
                "quantities": ["u", "thetao"],
            },
            {
                "name": "fe_cls",
                "type": "field_events",
                "field": "f_ext",
                "levels": [0.0],
                "holds": [{"offset": 0.1, "days": 0.125}],
                "by": ["hold", "field", "level", "class"],
            },
            {
                "name": "reg_cls",
                "type": "regions",
                "labels": "boxes",
                "by": ["cohort", "class"],
            },
            {
                "name": "mom_cls",
                "type": "age_moments",
                "ages_days": [2.0 / 24.0, 6.0 / 24.0],
                "by": ["cohort", "class"],
                "displacement": True,
                "across": "f_ext",
            },
            {
                "name": "path_main",
                "type": "along_path",
                "path_length": True,
                "extrema": ["u", "v", "thetao", "f_ext"],
                "exposure": {"labels": "boxes", "decay_per_day": [0.0, 0.5]},
            },
            {
                "name": "path_layer1",
                "type": "along_path",
                "exposure": {"labels": "layered", "layer": 1, "decay_per_day": [0.0, 0.25]},
            },
        ],
    }
    return dict(
        case=case, init=init, numerics=numerics, n_steps=n_steps,
        direction=+1, three_d=False, rotated=False, lattice=False,
        section=section, weights=_weights(init.n_particles),
    )


def _build_dim3_unrotated_case(tmp: Path, *, direction: int, delayed: bool,
                               beaching: bool, lattice: bool) -> dict:
    from tests._gen_golden_3d import RUN_DT, _init_state

    def depth_fn(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        if beaching:
            d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d

    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0] * 3
    case = synth.case_3d(
        n_time=len(eta), eta=eta, depth=depth_fn,
        calendar="proleptic_gregorian", scalars=True, node_velocity=True,
    )
    ds = case.ds.copy(deep=True)
    n_time = len(eta)

    if lattice:
        # Piecewise-constant w and spatially-uniform quantized thetao so exact
        # repeated extrema and exact z == limit contacts occur.
        w_pat = [0.0, 0.0, -0.005, -0.005, 0.0, 0.0, 0.005, 0.005] * 3
        ds["w"][:] = np.asarray(w_pat[:n_time], dtype=np.float64)[:, None, None]
        th_pat = [20.0, 20.0, 15.0, 15.0, 25.0, 25.0, 15.0, 15.0,
                  25.0, 25.0, 20.0, 20.0, 15.0, 15.0, 25.0, 25.0,
                  20.0, 20.0, 15.0, 15.0, 25.0, 25.0, 20.0, 20.0]
        ds["thetao"][:] = np.asarray(th_pat[:n_time], dtype=np.float64)[:, None, None]
        # Give a few shallow nodes a distinct value? No: uniform keeps exact ties.
        # Add one NaN node in so (used as a second scalar) only? Leave thetao clean.
    else:
        w_rec = 3.0e-3 * np.cos(2.0 * np.pi * np.arange(n_time) / 10.0)
        ds["w"][:] = w_rec[:, None, None]
        # One NaN thetao node to exercise NaN skipping in extrema.
        nan_idx = int(np.argmin((case.mesh.nodes_lon - 4.5) ** 2 + (case.mesh.nodes_lat - 5.5) ** 2))
        ds["thetao"][:, :, nan_idx] = np.nan
        # Make `so` vary around 20..40 m so `mld: so` creates mixed-layer contacts & non-contacts.
        sig = np.asarray(case.mesh.sigma, dtype=np.float64)
        mid = 0.5 * (sig[:-1] + sig[1:])
        lon_n = np.asarray(case.mesh.nodes_lon, dtype=np.float64)
        lat_n = np.asarray(case.mesh.nodes_lat, dtype=np.float64)
        times = np.arange(n_time, dtype=np.float64) * float(case.file_dt)
        mld_vals = (
            22.0 + 6.0 * (lon_n[None, None, :] - 5.0) - 4.0 * (lat_n[None, None, :] - 5.0)
            + 0.05 * mid[None, :, None] + 2.0e-4 * times[:, None, None]
        )
        mld_vals[:, :, nan_idx] = np.nan
        ds["so"] = (("time", "nz1", "nod2"), mld_vals, {"units": "m"})
    case = dataclasses.replace(case, ds=ds)

    if lattice:
        # (lon, lat, z, release_step, group_val)
        seeds = [
            (4.35, 4.65, 20.0, 0, 10),   # z == 20.0 == contact_depth == thetao at n=0,1; repeated z & thetao & f_ext
            (4.75, 4.95, 20.0, 0, 20),   # starts in strip 2 (f_ext=3), crosses into strip 3 (f_ext=1)
            (5.15, 5.15, 18.0, 2, 10),   # delayed release, starts inside contact layer
            (5.46, 4.75, 0.4, 0, 20),    # shallow strip -> beaches inside contact layer & resuspends
            (5.48, 5.20, 0.5, 2, 10),    # shallow strip delayed
            (5.96, 4.55, 15.0, 0, 20),   # leaves mesh east -> OUTSIDE
            (4.50, 5.30, 35.0, 0, 10),   # stays below contact depth, moves across field plateaus
            (4.90, 4.40, 72.0, 0, 20),   # outside cohort depth edges -> no_cohort
            (4.80, 5.00, 20.0, 25, 10),  # never released within n_steps
        ]
        n_steps = 18
    else:
        # (lon, lat, z, release_step_if_delayed, group_val)
        seeds = [
            (4.65, 4.55, 18.0, 0, 10),   # in contact at release step 0
            (4.85, 4.85, 28.0, 3, 20),   # delayed release
            (4.95, 5.15, 22.0, 6, 10),   # delayed release
            (5.15, 5.35, 36.0, 0, 20),   # deeper particle
            (5.30, 4.70, 14.0, 3, 10),   # crosses boxes
            (5.46, 4.70, 0.4, 0, 20),    # shallow strip -> beaches & resuspends (if beaching)
            (5.48, 5.25, 0.5, 3, 10),    # shallow strip delayed
            (4.52, 5.48, 25.0, 0, 20),   # near NaN thetao/so node
            (5.96, 4.45, 15.0, 0, 10),   # exits east when forward
            (4.04, 4.45, 15.0, 0, 20),   # exits west when backward
            (5.05, 5.65, 72.0, 6, 10),   # outside cohort depth edges -> no_cohort
            (5.00, 5.00, 20.0, 30, 20),  # never released within n_steps
            (5.51, 4.95, 0.4, 22, 10),   # delayed onto shallow strip at final dry window -> stays beached
        ]
        n_steps = 25 if (direction < 0 and beaching) else 20

    lon, lat, z, rel_raw, grp_raw = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    if delayed or lattice:
        rel = rel_raw.astype(np.int32)
    else:
        # Keep the last particle never-released even when delayed=False.
        rel = np.where(rel_raw >= n_steps, rel_raw, 0).astype(np.int32)
    groups = grp_raw.astype(np.int32)
    init = _init_state(case.mesh, lon, lat, z).replace(
        release_step=rel,
        status=np.where(rel > 0, NOT_RELEASED, ALIVE).astype(np.int32),
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    beach_cfg = (
        BeachingConfig(
            enabled=True, criteria=["depth"], depth_min=0.3, use_eta=True,
            resuspension="auto", min_wet_steps=1,
        )
        if beaching else BeachingConfig(enabled=False)
    )
    numerics = NumericsConfig(
        dt=RUN_DT, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, beaching=beach_cfg, output_freq=1,
    )
    lab_file = _write_layered_labels(tmp / "layered_3d.nc", 4.0, 6.0, step=0.25)
    fld_file = _write_single_entry_field(
        tmp / "field_3d.nc", 4.0, 6.0, step=0.2,
        mode="lattice" if lattice else "smooth",
    )
    grp_file = _write_groups(tmp / "groups_3d.nc", groups)
    mld_var = "thetao" if lattice else "so"

    section: Dict[str, Any] = {
        "classes": {"count": 4, "seed": 20261203},
        "end_record": True,
        "groups": {"file": grp_file, "var": "grp"},
        "variables": ["thetao", "so"],
        "weights": {"quantum": W_QUANTUM},
        "quantities": {
            "thetao": {"quantum": 0.01, "max": 50.0},
            "so": {"quantum": 0.01, "max": 60.0},
        },
        "grids": {
            "g": {"lonlat": {"lon": [4.0, 6.0, 0.25], "lat": [4.0, 6.0, 0.25]}},
            "gf": {"lonlat": {"lon": [4.0, 6.0, 0.2], "lat": [4.0, 6.0, 0.2]}},
        },
        "depth_bins": {"layers": [0.0, 20.0, 50.0, 100.0]},
        "labels": {
            "layered": {"grid": "g", "file": lab_file, "var": "label"},
            "boxes": {
                "grid": "g",
                "boxes": {
                    "west": [4.25, 5.0, 4.25, 5.75],
                    "east": [5.0, 5.75, 4.25, 5.75],
                },
            },
        },
        "fields": {
            "f_ext": {"grid": "gf", "file": fld_file, "var": "val"},
        },
        "windows": {"h": {"every_days": 0.25}},
        "cohorts": {
            "by": ["release_time", "release_depth"],
            "release_depth": {"edges_m": [0.0, 30.0, 60.0]},
        },
        "items": [
            {
                "name": "counts_cls",
                "type": "counts",
                "labels": "layered",
                "depth_bins": "layers",
                "by": ["label", "depth", "class"],
                "weighted": True,
            },
            {
                "name": "fail_cls",
                "type": "failures",
                "window": "h",
                "by": ["window", "class"],
            },
            {
                "name": "budget_main",
                "type": "budget",
                "window": "h",
                "by": ["window", "cohort", "group", "class"],
                "weighted": True,
            },
            {
                "name": "budget_ev",
                "type": "budget",
                "window": "h",
                "by": ["cohort", "window"],
                "every_steps": 2,
            },
            {
                "name": "snap_pos",
                "type": "snapshots",
                "labels": "layered",
                "by": ["cohort", "class", "group", "label"],
                "ages_days": [2.0 / 48.0, 6.0 / 48.0, 14.0 / 48.0],
                "per_particle": True,
                "weighted": True,
            },
            {
                "name": "h25_cls",
                "type": "horizon_crossings",
                "depth": 25.0,
                "by": ["direction", "class"],
            },
            {
                "name": "path_main",
                "type": "along_path",
                "path_length": True,
                "extrema": ["z", "u", "v", "w", "thetao", "f_ext"],
                "exposure": {"labels": "boxes", "decay_per_day": [0.0, 0.5]},
                "surface_contact": {"depth": 20.0},
            },
            {
                "name": "path_mld",
                "type": "along_path",
                "exposure": {"labels": "layered", "layer": 1, "decay_per_day": [0.0, 0.25]},
                "surface_contact": {"mld": mld_var},
            },
        ],
    }
    return dict(
        case=case, init=init, numerics=numerics, n_steps=n_steps,
        direction=direction, three_d=True, rotated=False, lattice=lattice,
        section=section, weights=_weights(init.n_particles),
        mld_var=mld_var, contact_depth=20.0,
    )


def _build_dim3_rotated_case(tmp: Path) -> dict:
    """3-D FESOM2 node case in the rotated frame with smooth analytic fields,
    step ends >= 1e-2 deg from every label edge, and extrema well separated."""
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

    n_time = 10
    dt = 3600.0
    times = np.arange(n_time, dtype=np.float64) * dt
    nz = zbar.size
    nz1 = zmid.size
    # Spatially varying u, v with strong meridional speed (v ~ 0.6 m/s) so replacing
    # mean latitude with start latitude shifts path_m well beyond 1e-9 relative, and
    # strictly changing u, v, w so every two extremum samples differ by >> 1e-6.
    u_geo = 1.0 + 0.08 * (lon_n[None, None, :] - 5.0) + 0.04 * (lat_n[None, None, :] - 5.0)
    v_geo = 0.6 + 0.05 * (lat_n[None, None, :] - 5.0)
    w_t = -2.0e-3 - 4.0e-4 * np.arange(n_time, dtype=np.float64)
    a0, alon, alat, az, at = ROT_THETAO
    s0, slon, slat, sz, st = ROT_SO
    thetao = (
        a0 + alon * (lon_n[None, None, :] - 5.0)
        + alat * (lat_n[None, None, :] - 5.0)
        + az * zmid[None, :, None] + at * times[:, None, None]
    )
    so = (
        s0 + slon * (lon_n[None, None, :] - 5.0)
        + slat * (lat_n[None, None, :] - 5.0)
        + sz * zmid[None, :, None] + st * times[:, None, None]
    )

    dp = tmp / "rot_data.nc"
    xr.Dataset(
        {
            "unod": (("time", "nz1", "nod2"), np.broadcast_to(u_geo, (n_time, nz1, nn)).copy()),
            "vnod": (("time", "nz1", "nod2"), np.broadcast_to(v_geo, (n_time, nz1, nn)).copy()),
            "w": (("time", "nz", "nod2"), np.broadcast_to(w_t[:, None, None], (n_time, nz, nn)).copy()),
            "ssh": (("time", "nod2"), np.zeros((n_time, nn), dtype=np.float64)),
            "thetao": (("time", "nz1", "nod2"), thetao, {"units": "degC"}),
            "so": (("time", "nz1", "nod2"), so, {"units": "m"}),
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
        (4.12, 4.15, 18.0),
        (4.15, 4.65, 25.0),
        (4.18, 5.15, 32.0),
        (4.20, 5.65, 36.0),
    ]
    lon, lat, z = (np.array(c, dtype=np.float64) for c in zip(*seeds))
    init = make_state(lon, lat, z).replace(
        release_step=np.zeros(lon.size, dtype=np.int32),
        status=np.full(lon.size, ALIVE, dtype=np.int32),
        failure_reason=np.zeros(lon.size, dtype=np.int8),
    )
    init = _maybe_rotate_seeds(init, mesh)
    numerics = NumericsConfig(
        dt=dt, integrator="rk2", uv_interp="barycentric", w_interp="barycentric",
        temporal_interp=True, output_freq=1,
    )
    n_steps = 5
    fld_file = _write_single_entry_field(tmp / "rot_field.nc", 3.0, 7.0, step=0.5, mode="linear")

    section: Dict[str, Any] = {
        "classes": {"count": 4, "seed": 17},
        "end_record": True,
        "variables": ["thetao", "so"],
        "weights": {"quantum": W_QUANTUM},
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}},
            "gf": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}},
        },
        "labels": {
            "boxes": {
                "grid": "g",
                "boxes": {
                    "west": [3.0, 5.0, 3.0, 7.0],
                    "east": [5.0, 7.0, 3.0, 7.0],
                },
            },
        },
        "fields": {
            "f_ext": {"grid": "gf", "file": fld_file, "var": "val"},
        },
        "windows": {"d": {"every": "1D"}},
        "cohorts": {"by": ["release_time"]},
        "items": [
            {
                "name": "counts_cls",
                "type": "counts",
                "labels": "boxes",
                "by": ["label", "class"],
                "weighted": True,
            },
            {
                "name": "budget_main",
                "type": "budget",
                "window": "d",
                "by": ["window", "cohort", "class"],
                "weighted": True,
            },
            {
                "name": "snap_pos",
                "type": "snapshots",
                "labels": "boxes",
                "by": ["cohort", "class", "label"],
                "ages_days": [1.0 / 24.0, 3.0 / 24.0, 5.0 / 24.0],
                "per_particle": True,
                "weighted": True,
            },
            {
                "name": "path_main",
                "type": "along_path",
                "path_length": True,
                "extrema": ["z", "u", "v", "w", "thetao", "f_ext"],
                "exposure": {"labels": "boxes", "decay_per_day": [0.0, 0.5]},
                "surface_contact": {"depth": 30.0},
            },
            {
                "name": "path_mld",
                "type": "along_path",
                "surface_contact": {"mld": "so"},
            },
        ],
    }
    return dict(
        case=case, init=init, numerics=numerics, n_steps=n_steps,
        direction=+1, three_d=True, rotated=True, lattice=False,
        section=section, weights=_weights(init.n_particles),
        mld_var="so", contact_depth=30.0,
    )


def _build_case(tmp: Path, spec: dict) -> dict:
    if spec.get("rotated"):
        return _build_dim3_rotated_case(tmp)
    if int(spec["dim"]) == 2:
        return _build_dim2_fwd_case(tmp)
    return _build_dim3_unrotated_case(
        tmp,
        direction=int(spec["direction"]),
        delayed=bool(spec.get("delayed", False)),
        beaching=bool(spec.get("beaching", False)),
        lattice=bool(spec.get("lattice", False)),
    )


# ---------------------------------------------------------------------------
# Runner & design preconditions
# ---------------------------------------------------------------------------

def _run_case(cfg: dict, tmp: Path, *, name: str = "run") -> dict:
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter, load_trajectories

    traj = tmp / f"{name}.nc"
    store = tmp / f"{name}_stats.zarr"
    dump: List[dict] = []
    case = cfg["case"]
    numerics = cfg["numerics"]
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
            particle_weights=cfg["weights"],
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
            realization_id=0, stats=stats, sample_vars=read_vars or None,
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
    orc = O.oracle(
        cfg["section"], steps,
        clock_attrs=attrs,
        planned_steps=cfg["n_steps"],
        particle_offset=0,
        three_d=cfg["three_d"],
        reason=steps.get("reason1"),
        particle_weights=cfg["weights"],
        samples=dump,
    )
    return dict(
        traj=traj, store=store, dump=dump, view=view,
        steps=steps, oracle=orc, attrs=attrs,
    )


def _assert_rotated_design_margins(cfg: dict, res: dict) -> None:
    """Assert rotated-case design margins: every step end >= 1e-2 deg from
    every label/grid edge; every extremum's two smallest and two largest
    samples per particle separated by > 1e-6; contact depth margins > 1e-3."""
    sec = cfg["section"]
    steps = res["steps"]
    n_steps, n_part = steps["status1"].shape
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
    lon_arr = np.asarray(lon_edges, dtype=np.float64)
    lat_arr = np.asarray(lat_edges, dtype=np.float64)
    min_dlon = float(np.min(np.abs(lon1[:, None] - lon_arr[None, :])))
    min_dlat = float(np.min(np.abs(lat1[:, None] - lat_arr[None, :])))
    assert min_dlon >= 1e-2, f"step end too close to a label/grid lon edge: {min_dlon}"
    assert min_dlat >= 1e-2, f"step end too close to a label/grid lat edge: {min_dlat}"

    r_all = np.maximum(steps["release_step"], 0)
    sidx = O._SampleIndex(res["dump"], steps, r_all)
    fspec = sec["fields"]["f_ext"]
    fld = O._Field(fspec, O._LonLatGrid(sec["grids"][fspec["grid"]]["lonlat"]))

    # Verify every particle's two smallest and two largest samples differ by > 1e-6.
    for q in ("z", "u", "v", "w", "thetao", "f_ext"):
        for p in range(n_part):
            r = int(steps["release_step"][p])
            vals: List[float] = []
            for g in range(n_steps):
                if g == r and int(steps["status0"][g, p]) == ALIVE:
                    if q == "z":
                        x = float(steps["z0"][g, p])
                    elif q == "f_ext":
                        x = fld.at(0, float(steps["lon0"][g, p]), float(steps["lat0"][g, p]))
                    else:
                        x = sidx.get(q, "start", g, p)
                    if math.isfinite(x):
                        vals.append(x)
                if int(steps["status1"][g, p]) == ALIVE:
                    if q == "z":
                        x = float(steps["z1"][g, p])
                    elif q == "f_ext":
                        x = fld.at(0, float(steps["lon1"][g, p]), float(steps["lat1"][g, p]))
                    else:
                        x = sidx.get(q, "end", g, p)
                    if math.isfinite(x):
                        vals.append(x)
            vals.sort()
            assert len(vals) >= 2, (q, p)
            assert vals[1] - vals[0] > 1e-6, f"rotated min tie margin failed for {q} p={p}: {vals[:2]}"
            assert vals[-1] - vals[-2] > 1e-6, f"rotated max tie margin failed for {q} p={p}: {vals[-2:]}"

    # Verify surface contact limits are well separated from particle depths.
    c_depth = float(cfg["contact_depth"])
    mld_var = str(cfg["mld_var"])
    for p in range(n_part):
        r = int(steps["release_step"][p])
        for g in range(n_steps):
            if g == r and int(steps["status0"][g, p]) == ALIVE:
                z0 = float(steps["z0"][g, p])
                assert abs(z0 - c_depth) > 1e-3, (p, g, "start", z0, c_depth)
                m0 = sidx.get(mld_var, "start", g, p)
                assert abs(z0 - m0) > 1e-3, (p, g, "start", z0, m0)
            if int(steps["status1"][g, p]) == ALIVE:
                z1 = float(steps["z1"][g, p])
                assert abs(z1 - c_depth) > 1e-3, (p, g, "end", z1, c_depth)
                m1 = sidx.get(mld_var, "end", g, p)
                assert abs(z1 - m1) > 1e-3, (p, g, "end", z1, m1)


def _assert_rotated_analytic_flow(cfg: dict, res: dict) -> None:
    """Verify sampled rotated-frame velocities and time-varying scalars against
    their analytic geographic formulas (catches a uniform time offset)."""
    attrs = res["attrs"]
    t_g0 = float.fromhex(attrs["t_g0_hex"])
    dt = float(attrs["dt"])
    direction = int(attrs["direction"])
    steps = res["steps"]
    a0, alon, alat, az, at = ROT_THETAO
    s0, slon, slat, sz, st = ROT_SO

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
        if q == "thetao":
            want = a0 + alon * (lon - 5.0) + alat * (lat - 5.0) + az * z + at * t
            np.testing.assert_allclose(val, want, rtol=0.0, atol=1e-3,
                                       err_msg=f"rotated thetao at step {g} {where}")
            checked_t += val.size
        elif q == "so":
            want = s0 + slon * (lon - 5.0) + slat * (lat - 5.0) + sz * z + st * t
            np.testing.assert_allclose(val, want, rtol=0.0, atol=1e-3,
                                       err_msg=f"rotated so at step {g} {where}")
            checked_t += val.size
    assert checked_t > 0


def _assert_lattice_preconditions(cfg: dict, res: dict) -> None:
    """Assert the lattice case produces exact extremum ties (z, thetao, f_ext)
    and exact boundary contacts (z == depth and z == mld)."""
    sec = cfg["section"]
    steps = res["steps"]
    n_steps, n_part = steps["status1"].shape
    r_all = np.maximum(steps["release_step"], 0)
    sidx = O._SampleIndex(res["dump"], steps, r_all)
    fspec = sec["fields"]["f_ext"]
    fld = O._Field(fspec, O._LonLatGrid(sec["grids"][fspec["grid"]]["lonlat"]))

    for q in ("z", "thetao", "f_ext"):
        min_ties = 0
        max_ties = 0
        for p in range(n_part):
            r = int(steps["release_step"][p])
            vals: List[float] = []
            for g in range(n_steps):
                if g == r and int(steps["status0"][g, p]) == ALIVE:
                    if q == "z":
                        x = float(steps["z0"][g, p])
                    elif q == "f_ext":
                        x = fld.at(0, float(steps["lon0"][g, p]), float(steps["lat0"][g, p]))
                    else:
                        x = sidx.get(q, "start", g, p)
                    if not math.isnan(x):
                        vals.append(x)
                if int(steps["status1"][g, p]) == ALIVE:
                    if q == "z":
                        x = float(steps["z1"][g, p])
                    elif q == "f_ext":
                        x = fld.at(0, float(steps["lon1"][g, p]), float(steps["lat1"][g, p]))
                    else:
                        x = sidx.get(q, "end", g, p)
                    if not math.isnan(x):
                        vals.append(x)
            if vals:
                mn, mx = min(vals), max(vals)
                if sum(1 for v in vals if v == mn) >= 2:
                    min_ties += 1
                if sum(1 for v in vals if v == mx) >= 2:
                    max_ties += 1
        assert min_ties > 0, f"lattice case must exercise equal minima for {q}"
        assert max_ties > 0, f"lattice case must exercise equal maxima for {q}"

    c_depth = float(cfg["contact_depth"])
    mld_var = str(cfg["mld_var"])
    eq_depth = 0
    eq_mld = 0
    for p in range(n_part):
        r = int(steps["release_step"][p])
        for g in range(n_steps):
            if g == r and int(steps["status0"][g, p]) == ALIVE:
                z0 = float(steps["z0"][g, p])
                if z0 == c_depth:
                    eq_depth += 1
                if z0 == sidx.get(mld_var, "start", g, p):
                    eq_mld += 1
            if int(steps["status1"][g, p]) == ALIVE:
                z1 = float(steps["z1"][g, p])
                if z1 == c_depth:
                    eq_depth += 1
                if z1 == sidx.get(mld_var, "end", g, p):
                    eq_mld += 1
    assert eq_depth > 0, "lattice case must hit z == contact_depth exactly"
    assert eq_mld > 0, "lattice case must hit z == mld exactly"


# ---------------------------------------------------------------------------
# Parametrized oracle runs
# ---------------------------------------------------------------------------

CASES = [
    pytest.param(dict(dim=2, direction=+1), id="dim2_fwd"),
    pytest.param(dict(dim=3, direction=+1), id="dim3_fwd"),
    pytest.param(dict(dim=3, direction=-1, delayed=True, beaching=True),
                 id="dim3_bwd_delayed_beaching"),
    pytest.param(dict(dim=3, direction=+1, rotated=True), id="dim3_fwd_rotated"),
    pytest.param(dict(dim=3, direction=+1, lattice=True, beaching=True),
                 id="dim3_fwd_lattice_beaching"),
]


@pytest.mark.parametrize("case", CASES)
def test_store_equals_the_oracle(case, tmp_path):
    """Store dense arrays, coordinates, tables and rows equal the every-step
    oracle across 2-D, 3-D, delayed/beaching, rotated and lattice cases."""
    cfg = _build_case(tmp_path, case)
    try:
        res = _run_case(cfg, tmp_path)
    finally:
        if case.get("rotated"):
            cfg["case"].ds.close()

    if case.get("rotated"):
        _assert_rotated_design_margins(cfg, res)
        _assert_rotated_analytic_flow(cfg, res)
    if case.get("lattice"):
        _assert_lattice_preconditions(cfg, res)

    assert_store_equals_oracle(res["view"], res["oracle"], rotated=bool(case.get("rotated")))

    # Non-vacuity preconditions per case.
    gen = res["view"]["gen"]
    set_t = gen["tables"]["_set"]
    path_t = gen["tables"]["path_main"]
    pos_t = gen["tables"]["snap_pos"]

    assert int(gen["dense"]["counts_cls"]["count"][0].sum()) > 0
    assert int(gen["dense"]["budget_main"]["count"][0].sum()) > 0
    assert np.any(path_t["path_m"][0] > 0.0)
    assert np.any(path_t["exposure_s"][0] > 0.0)
    assert np.any(pos_t["state"][0] == 1)

    if not cfg["three_d"]:
        assert "path_vertical_m" not in path_t
        assert "z" not in pos_t
        assert "release_z" in set_t
    else:
        assert "path_vertical_m" in path_t
        assert "z" in pos_t
        assert np.any(path_t["contact_entries"][0] > 0)
        assert np.any(gen["tables"]["path_mld"]["contact_entries"][0] > 0)

    if not case.get("rotated"):
        assert np.any(set_t["end_status"][0] == 2), "expected an outside particle in end_record"
        assert np.any(pos_t["state"][0] == 0), "expected a never-reached snapshot entry"
        assert np.any(pos_t["state"][0] == 3), "expected an outside snapshot entry"
        assert int(gen["dense"]["budget_main"]["no_cohort"][0].sum()) > 0
    if case.get("beaching") or not cfg["three_d"]:
        assert np.any(set_t["resuspensions"][0] > 0), "expected beaching and resuspension"
        assert np.any(pos_t["state"][0] == 2), "expected a beached snapshot entry"
    if (case.get("beaching") and case.get("delayed")) or not cfg["three_d"]:
        assert np.any(set_t["end_status"][0] == 1), "expected a standing beached particle in end_record"
    if cfg["three_d"] and not case.get("rotated"):
        assert np.any(path_t["first_contact_n"][0] == 0), "expected contact at release step 0"
        assert np.any(path_t["contact_entries"][0] >= 2), "expected multiple contact episodes"
        assert np.any(gen["tables"]["path_mld"]["contact_entries"][0] >= 2)


# ---------------------------------------------------------------------------
# Sampler dump coverage and oracle discrimination
# ---------------------------------------------------------------------------

def test_dump_is_what_the_oracle_needs(tmp_path):
    """Every ``(particle, quantity, instant)`` of an ``along_path`` extremum or
    ``mld`` sample is present in the sampler dump, while ``z`` and field names
    never enter it."""
    cfg = _build_case(tmp_path, dict(dim=3, direction=+1))
    res = _run_case(cfg, tmp_path)
    steps = res["steps"]
    dump = res["dump"]
    n_steps, n_part = steps["status1"].shape

    dumped_quantities = {str(r["quantity"]) for r in dump}
    assert "z" not in dumped_quantities and "f_ext" not in dumped_quantities
    assert {"u", "v", "w", "thetao", "so"} <= dumped_quantities

    r_all = np.maximum(steps["release_step"], 0)
    idx = O._SampleIndex(dump, steps, r_all)
    checked_start = 0
    checked_end = 0
    for p in range(n_part):
        r = int(steps["release_step"][p])
        for g in range(n_steps):
            if g == r and int(steps["status0"][g, p]) == ALIVE:
                for q in ("u", "v", "w", "thetao", "so"):
                    assert idx.has(q, "start", g, p), (g, p, q, "start")
                    checked_start += 1
            if int(steps["status1"][g, p]) == ALIVE:
                for q in ("u", "v", "w", "thetao", "so"):
                    assert idx.has(q, "end", g, p), (g, p, q, "end")
                    checked_end += 1
    assert checked_start > 0 and checked_end > 0


def test_oracle_rejects_a_wrong_store(tmp_path):
    """Altering one table value in a copy of the store turns the comparison
    red and names both the column and the particle."""
    import zarr

    cfg = _build_case(tmp_path, dict(dim=3, direction=+1))
    res = _run_case(cfg, tmp_path)
    assert_store_equals_oracle(res["view"], res["oracle"])

    # 1. Alter one along_path table float value at particle 2.
    bad_path = tmp_path / "wrong_path_stats.zarr"
    shutil.copytree(res["store"], bad_path)
    root = zarr.open_group(str(bad_path), mode="r+")
    arr = root["gen_000001/tables/path_main/path_m"]
    data = np.asarray(arr[...]).copy()
    data[2] = data[2] + 1.0
    arr[...] = data

    bad_view = _store_view(bad_path, verify=False)
    with pytest.raises(AssertionError, match=r"path_main\.path_m.*particle 2"):
        assert_store_equals_oracle(bad_view, res["oracle"])

    # 2. Alter one positions table value at particle 1.
    bad_pos = tmp_path / "wrong_pos_stats.zarr"
    shutil.copytree(res["store"], bad_pos)
    root2 = zarr.open_group(str(bad_pos), mode="r+")
    arr2 = root2["gen_000001/tables/snap_pos/lon"]
    data2 = np.asarray(arr2[...]).copy()
    data2[1, 0] = data2[1, 0] + 0.01
    arr2[...] = data2

    bad_view2 = _store_view(bad_pos, verify=False)
    with pytest.raises(AssertionError, match=r"snap_pos\.lon.*particle 1"):
        assert_store_equals_oracle(bad_view2, res["oracle"])

    # 3. Alter one _set end-record value at particle 0.
    bad_set = tmp_path / "wrong_set_stats.zarr"
    shutil.copytree(res["store"], bad_set)
    root3 = zarr.open_group(str(bad_set), mode="r+")
    arr3 = root3["gen_000001/tables/_set/end_status"]
    data3 = np.asarray(arr3[...]).copy()
    data3[0] = np.int8(2 if data3[0] != 2 else 1)
    arr3[...] = data3

    bad_view3 = _store_view(bad_set, verify=False)
    with pytest.raises(AssertionError, match=r"_set\.end_status.*particle 0"):
        assert_store_equals_oracle(bad_view3, res["oracle"])
