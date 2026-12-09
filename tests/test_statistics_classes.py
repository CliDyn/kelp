"""Tests for hash-assigned particle classes (``statistics.classes``) and ``by: class``."""
from __future__ import annotations

import copy
import dataclasses
import warnings
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.config import info_lines
from kelp.statistics.hashing import hash_classes
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.tracking import run_tracking
from tests._gen_statistics_golden import manifest_of
from tests._stats_chain import exec_driver
from tests._stats_synth import case_2d, case_2d_config, case_2d_yaml, case_3d, run, stats_for


TYPES = [
    "counts",
    "failures",
    "snapshots",
    "crossings",
    "horizon_crossings",
    "sums",
    "field_events",
    "regions",
    "age_moments",
]

_DERIVED_PREFIXES = (
    "steps_in_window",
    "mean_",
    "moment_",
    "cov_",
    "wmean_",
    "wmoment_",
    "wcov_",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _lonlat_field_file(tmp_path: Path, name: str = "field.nc") -> Path:
    """Small lon-lat scalar field (linear in longitude) for field_events."""
    lon = np.linspace(2.5, 7.5, 21)
    lat = np.linspace(2.5, 7.5, 21)
    ll, _ = np.meshgrid(lon, lat)
    ds = xr.Dataset(
        {"eta_bar": (("lat", "lon"), (ll - 5.0).astype(np.float64))},
        coords={"lon": lon, "lat": lat},
    )
    path = Path(tmp_path) / name
    ds.to_netcdf(path)
    return path


def _groups_file(tmp_path: Path, particle, job, group, *, name: str = "groups.nc",
                 var: str = "group", group_values=None) -> Path:
    """Write a minimal NetCDF groups file for tests combining class and group."""
    p = np.asarray(particle, dtype=np.int64)
    g = np.asarray(group, dtype=np.int32)
    j = np.asarray(job, dtype=np.int64)
    attrs = {}
    if group_values is not None:
        attrs["group_values"] = np.asarray(group_values, dtype=np.int32)
    ds = xr.Dataset(
        {"particle": ("row", p), "job": ("row", j), var: ("row", g)},
        attrs=attrs,
    )
    path = Path(tmp_path) / name
    ds.to_netcdf(path)
    return path


def _item_cfg(typ: str) -> Dict[str, Any]:
    """One item specification per dense type (without ``class`` in ``by``)."""
    specs: Dict[str, Dict[str, Any]] = {
        "counts": {"type": "counts", "by": ["cell"], "grid": "g"},
        "failures": {"type": "failures", "by": ["cell"], "grid": "g"},
        "snapshots": {
            "type": "snapshots", "by": ["label"], "labels": "reg",
            "ages_days": [2 / 24, 4 / 24],
        },
        "crossings": {
            "type": "crossings", "by": ["line", "direction"],
            "lines": {"inline": [{"name": "m", "coords": [[5.05, 3.0], [5.05, 7.0]]}]},
        },
        "horizon_crossings": {
            "type": "horizon_crossings", "by": ["direction"], "depth": 12.0,
        },
        "sums": {
            "type": "sums", "by": ["cell"], "grid": "g",
            "quantities": ["u", "v", "z"], "products": [["u", "u"]],
        },
        "field_events": {
            "type": "field_events", "field": "eta",
            "levels": [0.02],
            "holds": [{"days": 0.0, "offset": 0.0}],
            "by": ["hold", "field", "level", "direction"],
        },
        "regions": {
            "type": "regions", "labels": "reg", "by": ["window"], "window": "w1",
            "first_entries": True, "duration_bins": "stay",
        },
        "age_moments": {
            "type": "age_moments", "ages_days": [2 / 24, 4 / 24],
            "displacement": True, "velocity": True, "davis": True,
            "by": [],
        },
    }
    return copy.deepcopy(specs[typ])


def _section_for(typ: str, field_path: Path, *, k: int = 4, seed: int = 20261203,
                 job: int = 0) -> Dict[str, Any]:
    base = _item_cfg(typ)
    without = copy.deepcopy(base)
    without["name"] = "item_no"
    with_c = copy.deepcopy(base)
    with_c["name"] = "item_cls"
    with_c["by"] = list(base.get("by", [])) + ["class"]
    return {
        "job": job,
        "classes": {"count": k, "seed": seed},
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}},
            "fg": {"lonlat": {"file": str(field_path)}},
        },
        "labels": {
            "reg": {
                "grid": "g",
                "boxes": {
                    "west": [3.0, 5.05, 3.0, 7.0],
                    "east": [5.05, 7.0, 3.0, 7.0],
                },
            },
        },
        "windows": {"w1": {"every_days": 1.0}},
        "age_bins": {"stay": {"every_days": 1.0 / 24.0, "max_days": 4.0 / 24.0}},
        "fields": {"eta": {"grid": "fg", "file": str(field_path), "var": "eta_bar"}},
        "items": [without, with_c],
    }


def _primary_var(typ: str) -> str:
    if typ == "sums":
        return "n"
    if typ == "regions":
        return "entries"
    if typ == "age_moments":
        return "n_disp"
    return "count"


def _split(seeds: Path, k: int, outdir: Path):
    import sys

    utils_dir = str(Path(__file__).resolve().parents[1] / "utils")
    if utils_dir not in sys.path:
        sys.path.insert(0, utils_dir)
    from split_seeds import split_seeds

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return split_seeds(seeds, k, outdir=outdir)


# ---------------------------------------------------------------------------
# All nine dense item types: sum over class and single-particle placement
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("typ", TYPES)
def test_sum_over_class_is_the_item_without_class(typ, tmp_path):
    case = case_3d(n_time=8, calendar="proleptic_gregorian", node_velocity=True)
    field_path = _lonlat_field_file(tmp_path)
    n_p = 16
    lon = np.array([
        4.95, 5.00, 5.02, 4.98, 5.01, 6.95, 4.96, 5.03,
        4.99, 5.00, 6.95, 4.97, 5.00, 6.95, 4.98, 5.01,
    ], dtype=np.float64)
    lat = np.linspace(4.2, 5.8, n_p)
    z = np.array([
        5.0, 15.0, 25.0, 11.5, 15.0, 10.0, 8.0, 18.0,
        11.5, 10.0, 10.0, 12.0, 11.5, 10.0, 12.0, 15.0,
    ], dtype=np.float64)
    init = make_state(lon, lat, z=z)

    sec = _section_for(typ, field_path, k=4, seed=20261203)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True,
                         uv_interp="barycentric")
    store = tmp_path / f"{typ}.zarr"
    st_set = stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=5,
                       numerics=num, output_path=str(store))
    run(case, init, num, n_steps=5, stats=st_set)
    res = open_statistics(str(store))

    ds_no = res.items["item_no"]
    ds_cls = res.items["item_cls"]
    assert ds_cls["class"].values.tolist() == [0, 1, 2, 3]
    assert ds_cls["class"].dtype == np.int32

    for vname, da_no in ds_no.data_vars.items():
        if vname.startswith(_DERIVED_PREFIXES) or vname == "open_stays":
            continue
        da_cls = ds_cls[vname]
        if "class" in da_cls.dims:
            np.testing.assert_array_equal(
                da_cls.sum("class").values, da_no.values,
                err_msg=f"{typ}.{vname}",
            )
        else:
            np.testing.assert_array_equal(
                da_cls.values, da_no.values,
                err_msg=f"{typ}.{vname}",
            )

    # Confirm non-trivial counts across classes.
    pvar = _primary_var(typ)
    total = int(ds_cls[pvar].sum())
    if typ == "snapshots":
        total += int(ds_cls["ended"].sum())
    assert total > 0, typ


@pytest.mark.parametrize("typ", TYPES)
def test_every_contribution_lands_in_the_class_of_its_particle(typ, tmp_path):
    case = case_3d(n_time=8, calendar="proleptic_gregorian", node_velocity=True)
    field_path = _lonlat_field_file(tmp_path)
    n_p = 8
    k = 4
    seed = 20261203
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True,
                         uv_interp="barycentric")

    # Particle 0 -> class 1, particle 3 -> class 3 (for seed=20261203, job=0, K=4).
    for active_i in (0, 3):
        expected_cls = int(hash_classes(seed, 0, np.array([active_i], dtype=np.int64), k)[0])
        lon = np.full(n_p, 5.00, dtype=np.float64)
        lat = np.full(n_p, 5.00, dtype=np.float64)
        z = np.full(n_p, 11.5, dtype=np.float64)
        if typ == "failures":
            lon[active_i] = 6.95
            z[active_i] = 10.0
        elif typ == "crossings":
            lon[active_i] = 5.02
        elif typ == "horizon_crossings":
            # In case_3d, w moves particles vertically across z = 12 m from z = 15 m.
            z[active_i] = 15.0
        rel = np.full(n_p, 999, dtype=np.int32)
        rel[active_i] = 0
        status = np.full(n_p, int(ParticleStatus.NOT_RELEASED), dtype=np.int8)
        status[active_i] = int(ParticleStatus.ALIVE)
        init = make_state(lon, lat, z=z).replace(release_step=rel, status=status)

        sec = _section_for(typ, field_path, k=k, seed=seed)
        store = tmp_path / f"{typ}_{active_i}.zarr"
        st_set = stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=5,
                           numerics=num, output_path=str(store))
        run(case, init, num, n_steps=5, stats=st_set)
        ds_cls = open_statistics(str(store)).items["item_cls"]

        any_nonzero = False
        for vname, da in ds_cls.data_vars.items():
            if vname.startswith(_DERIVED_PREFIXES) or vname == "open_stays":
                continue
            if "class" not in da.dims:
                continue
            for c in range(k):
                sub = da.sel({"class": c}).values
                if c == expected_cls:
                    if np.any(sub != 0):
                        any_nonzero = True
                else:
                    assert np.all(sub == 0), f"{typ} p={active_i} {vname} class={c}"
        assert any_nonzero, f"{typ} p={active_i} had no non-zero contribution"


# ---------------------------------------------------------------------------
# Coordinate, dim order, uint8 stride safety, small run K
# ---------------------------------------------------------------------------

def test_class_coordinate_and_position_in_by(tmp_path):
    case = case_2d(n_time=6, calendar="proleptic_gregorian")
    sec = {
        "classes": {"count": 5, "seed": 11},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "windows": {"w": {"every_days": 1.0}},
        "items": [
            {"name": "c", "type": "counts", "by": ["cell", "class", "window"],
             "grid": "g", "window": "w"},
        ],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / "pos.zarr"
    init = make_state(np.linspace(4.0, 5.5, 6), np.linspace(4.0, 5.5, 6))
    st_set = stats_for(sec, case, tmp_path, n_particles=6, planned_steps=3,
                       numerics=num, output_path=str(store))
    run(case, init, num, n_steps=3, stats=st_set)
    ds = open_statistics(str(store)).items["c"]
    assert ds["count"].dims == ("cell", "class", "window")
    assert ds["class"].dtype == np.int32
    assert ds["class"].values.tolist() == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("n_cells", [100, 400])
def test_class_before_a_long_dim_does_not_wrap(n_cells, tmp_path):
    """``by: [class, cell]`` with stride 100 or 400: casting uint8 to int64
    prevents wrap (3 * 100 -> 44 in uint8) and OverflowError (3 * 400)."""
    case = case_2d(n_time=5)
    n_lon = 10 if n_cells == 100 else 20
    n_lat = 10 if n_cells == 100 else 20
    dlon = 4.0 / n_lon
    dlat = 4.0 / n_lat
    seed = 20261203
    k = 4
    n_p = 16
    cls_expected = hash_classes(seed, 0, np.arange(n_p, dtype=np.int64), k)
    assert set(cls_expected.tolist()) == {0, 1, 2, 3}

    sec = {
        "classes": {"count": k, "seed": seed},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, dlon], "lat": [3.0, 7.0, dlat]}}},
        "items": [
            {"name": "no_cls", "type": "counts", "by": ["cell"], "grid": "g"},
            {"name": "with_cls", "type": "counts", "by": ["class", "cell"], "grid": "g"},
        ],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / f"wrap_{n_cells}.zarr"
    init = make_state(np.linspace(3.5, 5.5, n_p), np.linspace(3.5, 5.5, n_p))
    st_set = stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=3,
                       numerics=num, output_path=str(store))
    run(case, init, num, n_steps=3, stats=st_set)
    res = open_statistics(str(store))
    ds_no = res.items["no_cls"]
    ds_cls = res.items["with_cls"]
    assert ds_cls["count"].dims == ("class", "cell")
    assert ds_cls["count"].sizes["cell"] == n_cells
    np.testing.assert_array_equal(ds_cls["count"].sum("class").values, ds_no["count"].values)
    # Each class c holds exactly 3 * count(cls_expected == c) particle-steps.
    for c in range(k):
        want = 3 * int(np.sum(cls_expected == c))
        assert int(ds_cls["count"].sel({"class": c}).sum()) == want


def test_class_dim_has_every_class_in_a_small_run(tmp_path):
    """3 particles with K = 8 still produce a class dim of length 8 (0..7)."""
    case = case_2d(n_time=5)
    seed = 20261203
    k = 8
    # Classes for particles 0..2 with seed 20261203, job 0, K=8 are [1, 0, 4] (max = 4 < 7).
    assert hash_classes(seed, 0, np.arange(3, dtype=np.int64), k).tolist() == [1, 0, 4]
    sec = {
        "classes": {"count": k, "seed": seed},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "class"], "grid": "g"}],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / "small.zarr"
    init = make_state(np.array([4.0, 4.5, 5.0]), np.array([4.0, 4.5, 5.0]))
    st_set = stats_for(sec, case, tmp_path, n_particles=3, planned_steps=2,
                       numerics=num, output_path=str(store))
    run(case, init, num, n_steps=2, stats=st_set)
    ds = open_statistics(str(store)).items["c"]
    assert ds["count"].sizes["class"] == 8
    assert ds["class"].values.tolist() == list(range(8))
    for c in range(8):
        expected = 2 if c in (0, 1, 4) else 0
        assert int(ds["count"].sel({"class": c}).sum()) == expected


# ---------------------------------------------------------------------------
# Snapshots side arrays, class + group together, weights + two layers
# ---------------------------------------------------------------------------

def test_snapshot_side_arrays_carry_class_after_cohort(tmp_path):
    """``by: [cohort, class, label]`` with a particle lacking a cohort:
    ``outside`` and ``ended`` carry ``class`` after ``cohort``; row sum holds
    per ``(snapshot_age, cohort, class)``."""
    case = case_2d(n_time=8, u=0.0, v=0.0)
    seed = 20261203
    k = 4
    n_p = 10
    cls_arr = hash_classes(seed, 0, np.arange(n_p, dtype=np.int64), k)
    # Verify seed gives at least two classes among particles 1..9 (0 has no cohort).
    assert len(set(cls_arr[1:].tolist())) >= 3

    # Particle 0 is released at lat=6.5 (outside release_label -> no_cohort).
    # Particles 1..9: mix of in-box (4.0, 4.0) and out-of-box (6.5, 6.5) at step end,
    # and mix of ALIVE, BEACHED, OUTSIDE so both outside and ended are populated
    # across multiple classes.
    lon_rel = np.array([6.5, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    lat_rel = np.array([6.5, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    rel_step = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)
    init = make_state(lon_rel, lat_rel).replace(
        release_step=rel_step,
        status=np.where(rel_step > 0, int(ParticleStatus.NOT_RELEASED),
                        int(ParticleStatus.ALIVE)).astype(np.int8),
    )

    sec = {
        "classes": {"count": k, "seed": seed},
        "cohorts": {
            "by": ["release_time", "release_label"],
            "release_label": {"labels": "src"},
        },
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {
            "src": {"grid": "g", "boxes": {"origin": [3.0, 5.0, 3.0, 5.0]}},
            "dst": {"grid": "g", "boxes": {"box": [3.0, 5.0, 3.0, 5.0]}},
        },
        "items": [
            {"name": "s_no", "type": "snapshots", "by": ["cohort", "label"],
             "labels": "dst", "ages_days": [1 / 24, 2 / 24]},
            {"name": "s_cls", "type": "snapshots", "by": ["cohort", "class", "label"],
             "labels": "dst", "ages_days": [1 / 24, 2 / 24]},
        ],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / "snap_cls.zarr"
    st_set = stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=4,
                       numerics=num, output_path=str(store))
    st_set.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=num, t_g0=0.0,
                 on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
                 n_steps=4, particle_offset=0, realization_id=0)

    # Step-end positions: particles 1 (class 0), 3 (class 3), 5 (class 1) sit outside dst box;
    # others sit inside.  Particles 4 (class 0), 7 (class 2) beach; particle 8 (class 0) exits.
    lon_step = np.array([6.5, 6.5, 4.0, 6.5, 4.0, 6.5, 4.0, 4.0, 4.0, 4.0])
    lat_step = np.array([6.5, 6.5, 4.0, 6.5, 4.0, 6.5, 4.0, 4.0, 4.0, 4.0])
    A, B, O, NR = (int(ParticleStatus.ALIVE), int(ParticleStatus.BEACHED),
                   int(ParticleStatus.OUTSIDE), int(ParticleStatus.NOT_RELEASED))
    statuses = [
        [A, A, A, A, B, NR, NR, NR, NR, NR],
        [A, A, A, A, B, A,  A,  B,  O,  A],
        [A, A, A, A, B, A,  A,  B,  O,  A],
        [A, A, A, A, B, A,  A,  B,  O,  A],
    ]
    prev = init
    for g, st_row in enumerate(statuses):
        cur = init.replace(
            lon=lon_step.copy(),
            lat=lat_step.copy(),
            status=np.array(st_row, dtype=init.status.dtype),
        )
        st_set.update(prev, cur, g)
        prev = cur
    st_set.commit(3)

    res = open_statistics(str(store))
    s_no, s_cls = res.items["s_no"], res.items["s_cls"]

    assert s_cls["outside"].dims == ("snapshot_age", "cohort", "class", "layer")
    assert s_cls["ended"].dims == ("snapshot_age", "cohort", "class", "end_state")
    assert s_cls["no_cohort"].dims == ("snapshot_age",)
    assert s_cls["no_cohort"].values.tolist() == [1, 1]

    np.testing.assert_array_equal(s_cls["count"].sum("class").values, s_no["count"].values)
    np.testing.assert_array_equal(s_cls["outside"].sum("class").values, s_no["outside"].values)
    np.testing.assert_array_equal(s_cls["ended"].sum("class").values, s_no["ended"].values)

    # Row sum per (snapshot_age, cohort, class) equals exact particle count of (cohort, class).
    row_sum = (
        s_cls["count"].sum("label").isel(layer=0)
        + s_cls["outside"].isel(layer=0)
        + s_cls["ended"].sum("end_state")
    )
    # Cohort 0 holds particles 1..4 (rel_step=0), cohort 1 holds particles 5..9 (rel_step=1).
    expected_counts = np.zeros((2, k), dtype=np.int64)
    for p_i in range(1, 5):
        expected_counts[0, int(cls_arr[p_i])] += 1
    for p_i in range(5, 10):
        expected_counts[1, int(cls_arr[p_i])] += 1
    for age_idx in range(2):
        np.testing.assert_array_equal(row_sum.isel(snapshot_age=age_idx).values, expected_counts)

    # Ensure both outside and ended have non-zero entries in multiple classes.
    assert int((s_cls["outside"].sum(("snapshot_age", "cohort", "layer")) > 0).sum()) >= 2
    assert int((s_cls["ended"].sum(("snapshot_age", "cohort", "end_state")) > 0).sum()) >= 2


def test_class_and_group_together(tmp_path):
    """``class`` listed before ``group`` in ``by``: ``count`` follows ``by``,
    ``snapshots`` side arrays keep fixed order ``(..., group, class, ...)``;
    ``age_moments`` carries both dims on all moment arrays and ``ended``, and
    neither on ``no_cohort`` or ``no_field``."""
    case = case_2d(n_time=8, u=0.2, v=0.0)
    seed = 20261203
    k = 3
    n_p = 12
    cls_arr = hash_classes(seed, 0, np.arange(n_p, dtype=np.int64), k)
    grp_vals = np.array([10, 20], dtype=np.int32)
    grp_arr = np.array([10, 20] * 6, dtype=np.int32)
    gpath = _groups_file(
        tmp_path, np.arange(n_p), np.zeros(n_p, dtype=np.int64), grp_arr,
        group_values=grp_vals,
    )
    field_path = _lonlat_field_file(tmp_path)

    # Particle 0 released outside the field & release box -> hits no_cohort / no_field.
    lon = np.array([2.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    lat = np.array([2.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0])
    rel = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=np.int32)
    init = make_state(lon, lat).replace(
        release_step=rel,
        status=np.where(rel > 0, int(ParticleStatus.NOT_RELEASED),
                        int(ParticleStatus.ALIVE)).astype(np.int8),
    )

    sec = {
        "classes": {"count": k, "seed": seed},
        "groups": {"file": str(gpath), "var": "group"},
        "cohorts": {
            "by": ["release_time", "release_label"],
            "release_label": {"labels": "src"},
        },
        "grids": {
            "g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}},
            "fg": {"lonlat": {"file": str(field_path)}},
        },
        "labels": {
            "src": {"grid": "g", "boxes": {"origin": [3.0, 5.5, 3.0, 5.5]}},
            "dst": {"grid": "g", "boxes": {"box": [3.0, 5.0, 3.0, 5.0]}},
        },
        "fields": {"eta": {"grid": "fg", "file": str(field_path), "var": "eta_bar"}},
        "quantities": {"eta": {"quantum": 0.01, "max": 10.0}},
        "items": [
            {
                "name": "snap_cg", "type": "snapshots",
                "by": ["cohort", "class", "group", "label"],
                "labels": "dst", "ages_days": [1 / 24, 2 / 24],
            },
            {
                "name": "am_gc", "type": "age_moments",
                "by": ["cohort", "group", "class", "field_index"],
                "ages_days": [1 / 24, 2 / 24],
                "displacement": True, "across": "eta",
            },
        ],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / "cls_grp.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        st_set = stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=5,
                           numerics=num, output_path=str(store))
    st_set.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=num, t_g0=0.0,
                 on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
                 n_steps=5, particle_offset=0, realization_id=0)

    lon_end = np.array([2.0, 4.1, 6.5, 4.1, 6.5, 4.1, 4.1, 6.5, 4.1, 6.5, 4.1, 4.1])
    lat_end = np.array([2.0, 4.1, 6.5, 4.1, 6.5, 4.1, 4.1, 6.5, 4.1, 6.5, 4.1, 4.1])
    A, B, O, NR = (int(ParticleStatus.ALIVE), int(ParticleStatus.BEACHED),
                   int(ParticleStatus.OUTSIDE), int(ParticleStatus.NOT_RELEASED))
    statuses = [
        [A, A, A, B, A, O, NR, NR, NR, NR, NR, NR],
        [A, A, A, B, A, O, A,  A,  B,  A,  O,  A],
        [A, A, A, B, A, O, A,  A,  B,  A,  O,  A],
        [A, A, A, B, A, O, A,  A,  B,  A,  O,  A],
        [A, A, A, B, A, O, A,  A,  B,  A,  O,  A],
    ]
    prev = init
    for g, st_row in enumerate(statuses):
        cur = init.replace(
            lon=lon_end.copy(),
            lat=lat_end.copy(),
            status=np.array(st_row, dtype=init.status.dtype),
        )
        st_set.update(prev, cur, g)
        prev = cur
    st_set.commit(4)

    res = open_statistics(str(store))
    snap = res.items["snap_cg"]
    assert snap["count"].dims == ("cohort", "class", "group", "layer", "label", "snapshot_age")
    assert snap["outside"].dims == ("snapshot_age", "cohort", "group", "class", "layer")
    assert snap["ended"].dims == ("snapshot_age", "cohort", "group", "class", "end_state")

    row_sum = (
        snap["count"].sum("label").isel(layer=0).transpose("snapshot_age", "cohort", "group", "class")
        + snap["outside"].isel(layer=0)
        + snap["ended"].sum("end_state")
    )
    expected = np.zeros((2, 2, k), dtype=np.int64)
    for p_i in range(1, n_p):
        c_idx = 0 if p_i < 6 else 1
        g_idx = 0 if grp_arr[p_i] == 10 else 1
        expected[c_idx, g_idx, int(cls_arr[p_i])] += 1
    for age_idx in range(2):
        np.testing.assert_array_equal(row_sum.isel(snapshot_age=age_idx).values, expected)

    am = res.items["am_gc"]
    for vname in ("n_disp", "sum_dx", "sum_dy", "n_field", "sum_c", "ended"):
        assert "group" in am[vname].dims and "class" in am[vname].dims, vname
    assert am["no_cohort"].dims == ("moment_age",)
    assert am["no_field"].dims == ("moment_age",)
    assert int(am["n_disp"].sum()) > 0
    assert int(am["ended"].sum()) > 0


def test_kelp_info_with_by_class(tmp_path):
    """``info_lines`` reports K times the bins for an item with ``by: class``."""
    sec = {
        "classes": {"count": 6, "seed": 20261203},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [
            {"name": "base", "type": "counts", "by": ["cell"], "grid": "g"},
            {"name": "split", "type": "counts", "by": ["cell", "class"], "grid": "g"},
        ],
    }
    cfg = case_2d_config(tmp_path / "info_cls", n_particles=4, n_steps=4, statistics=sec)
    with xr.open_dataset(cfg.data.ncinput) as ds:
        lines = info_lines(cfg, ds)
    base_line = [ln for ln in lines if "item base " in ln]
    split_line = [ln for ln in lines if "item split " in ln]
    assert len(base_line) == 1 and len(split_line) == 1
    # 16 cells vs 16 * 6 = 96 bins
    assert "16 bins" in base_line[0]
    assert "96 bins" in split_line[0]


def test_weighted_item_with_class_and_two_label_layers(tmp_path):
    """Weighted label item with two layers and ``by: class``: weight twins carry
    ``class``, ``outside`` / ``outside_weight`` keep ``(layer,)`` unchanged."""
    case = case_2d(n_time=6)
    seed = 20261203
    k = 4
    n_p = 8
    lon_l = np.array([3.5, 4.5, 5.5, 6.5])
    lat_l = np.array([3.5, 4.5, 5.5, 6.5])
    # 2 layers on the 4x4 grid (n_cells = 16); mark cell 15 as outside (-1) in layer 1.
    lab_data = np.zeros((2, 4, 4), dtype=np.int32)
    lab_data[0, :, :2] = 0
    lab_data[0, :, 2:] = 1
    lab_data[1, :2, :] = 0
    lab_data[1, 2:, :] = 1
    lab_data[1, 3, 3] = -1
    lab_path = tmp_path / "labels2.nc"
    xr.Dataset(
        {"reg": (("layer", "lat", "lon"), lab_data)},
        coords={"layer": np.array([0, 1], dtype=np.int32), "lat": lat_l, "lon": lon_l},
    ).to_netcdf(lab_path)

    sec = {
        "classes": {"count": k, "seed": seed},
        "weights": {"quantum": 0.5},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "labels": {"L2": {"grid": "g", "file": str(lab_path), "var": "reg"}},
        "items": [
            {"name": "w_no", "type": "counts", "by": ["label"], "labels": "L2", "weighted": True},
            {"name": "w_cls", "type": "counts", "by": ["label", "class"], "labels": "L2",
             "weighted": True},
        ],
    }
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    store = tmp_path / "weighted_2l.zarr"
    init = make_state(
        np.array([3.5, 4.5, 5.5, 6.2, 3.5, 4.5, 5.5, 6.2]),
        np.array([3.5, 4.5, 5.5, 6.5, 4.5, 5.5, 3.5, 6.5]),
    )
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    st_set = stats_for(sec, case, tmp_path, n_particles=n_p, planned_steps=3,
                       numerics=num, output_path=str(store), particle_weights=weights)
    run(case, init, num, n_steps=3, stats=st_set)
    res = open_statistics(str(store))
    w_no, w_cls = res.items["w_no"], res.items["w_cls"]

    assert w_cls["count"].dims == ("layer", "label", "class")
    assert w_cls["weight"].dims == ("layer", "label", "class")
    assert w_cls["outside"].dims == ("layer",)
    assert w_cls["outside_weight"].dims == ("layer",)

    np.testing.assert_array_equal(w_cls["count"].sum("class").values, w_no["count"].values)
    np.testing.assert_array_equal(w_cls["weight"].sum("class").values, w_no["weight"].values)
    np.testing.assert_array_equal(w_cls["outside"].values, w_no["outside"].values)
    np.testing.assert_array_equal(w_cls["outside_weight"].values, w_no["outside_weight"].values)
    assert int(w_cls["outside"].sel(layer=1)) > 0
    assert int(w_cls["outside_weight"].sel(layer=1)) > 0


# ---------------------------------------------------------------------------
# Job key, shards, jobs merge, resume
# ---------------------------------------------------------------------------

def test_job_key_changes_the_classes(tmp_path):
    """Seed 20261203, K = 8: particle 1 is in class 0 for job 0 and class 5 for job 3."""
    case = case_2d(n_time=5)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    # Only particle 1 is active (particle 0 never released).
    rel = np.array([999, 0], dtype=np.int32)
    status = np.array([int(ParticleStatus.NOT_RELEASED), int(ParticleStatus.ALIVE)], dtype=np.int8)
    init = make_state(np.array([4.0, 4.5]), np.array([4.0, 4.5])).replace(
        release_step=rel, status=status,
    )
    for job, expected_cls in ((0, 0), (3, 5)):
        sec = {
            "job": job,
            "classes": {"count": 8, "seed": 20261203},
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
            "items": [{"name": "c", "type": "counts", "by": ["cell", "class"], "grid": "g"}],
        }
        store = tmp_path / f"job_{job}.zarr"
        st_set = stats_for(sec, case, tmp_path, n_particles=2, planned_steps=3,
                           numerics=num, output_path=str(store))
        run(case, init, num, n_steps=3, stats=st_set)
        ds = open_statistics(str(store)).items["c"]
        per_class = [int(ds["count"].sel({"class": c}).sum()) for c in range(8)]
        want = [3 if c == expected_cls else 0 for c in range(8)]
        assert per_class == want


def test_three_shards_equal_the_single_run_by_class(tmp_path):
    """Three particle shards merged with ``--kind shards`` equal the single run."""
    sec = {
        "classes": {"count": 8, "seed": 20261203},
        "headroom": {"particles": 30, "steps": 10},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [
            {"name": "c", "type": "counts", "by": ["cell", "class"], "grid": "g"},
            {"name": "s", "type": "snapshots", "by": ["cell", "class"], "grid": "g",
             "ages_days": [2 / 24]},
        ],
    }
    cfg = case_2d_config(tmp_path / "single", n_particles=30, n_steps=4, statistics=sec)
    run_tracking(cfg, verbose=False)
    ref_store = Path(cfg.data.output_path).with_name(
        f"{Path(cfg.data.output_path).stem}_stats.zarr")

    shard_dir = tmp_path / "shards"
    shard_dir.mkdir()
    shard_files = _split(Path(cfg.data.inicloud), 3, shard_dir)
    shard_stores = []
    for i, sf in enumerate(shard_files):
        out_p = tmp_path / f"sh_{i}.nc"
        scfg = dataclasses.replace(
            cfg,
            data=dataclasses.replace(cfg.data, inicloud=str(sf), output_path=str(out_p)),
        )
        run_tracking(scfg, verbose=False)
        shard_stores.append(str(out_p.with_name(f"{out_p.stem}_stats.zarr")))

    merged = tmp_path / "merged_shards.zarr"
    concat_statistics(shard_stores, str(merged), kind="shards")

    m_ref = manifest_of(ref_store)
    m_mrg = manifest_of(merged)
    # Compare every dense array's layout and SHA-256 (generation attrs differ in uuid/merged_from).
    ref_dense = {k: v for k, v in m_ref.items() if "dense" in k.split("/")[1:-1]}
    mrg_dense = {k: v for k, v in m_mrg.items() if "dense" in k.split("/")[1:-1]}
    assert sorted(ref_dense) == sorted(mrg_dense)
    for k in ref_dense:
        assert mrg_dense[k] == ref_dense[k], k


def test_two_jobs_add_by_class_coordinate(tmp_path):
    """Two jobs merged with ``--kind jobs`` add along the ``class`` coordinate."""
    sec0 = {
        "job": 0,
        "classes": {"count": 4, "seed": 20261203},
        "headroom": {"particles": 20, "steps": 10},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "class"], "grid": "g"}],
    }
    sec1 = copy.deepcopy(sec0)
    sec1["job"] = 1

    cfg0 = case_2d_config(tmp_path / "exp", n_particles=10, n_steps=3, statistics=sec0)
    from kelp.statistics.config import parse_statistics

    out1 = tmp_path / "exp" / "out_j1.nc"
    cfg1 = dataclasses.replace(
        cfg0,
        data=dataclasses.replace(cfg0.data, output_path=str(out1)),
        statistics=parse_statistics(sec1, tmp_path / "exp"),
    )
    run_tracking(cfg0, verbose=False)
    run_tracking(cfg1, verbose=False)
    st0 = Path(cfg0.data.output_path).with_name(f"{Path(cfg0.data.output_path).stem}_stats.zarr")
    st1 = Path(cfg1.data.output_path).with_name(f"{Path(cfg1.data.output_path).stem}_stats.zarr")

    merged = tmp_path / "merged_jobs.zarr"
    concat_statistics([str(st0), str(st1)], str(merged), kind="jobs")

    d0 = open_statistics(str(st0)).items["c"]["count"]
    d1 = open_statistics(str(st1)).items["c"]["count"]
    dm = open_statistics(str(merged)).items["c"]["count"]
    assert dm["class"].values.tolist() == [0, 1, 2, 3]
    for c in range(4):
        np.testing.assert_array_equal(
            dm.sel({"class": c}).values,
            d0.sel({"class": c}).values + d1.sel({"class": c}).values,
        )


def test_class_is_recomputed_on_resume_and_not_in_the_restart(tmp_path):
    """No restart array holds classes; two legs merged equal the uncut run."""
    sec = {
        "classes": {"count": 4, "seed": 20261203},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 1.0], "lat": [3.0, 7.0, 1.0]}}},
        "items": [{"name": "c", "type": "counts", "by": ["cell", "class"], "grid": "g"}],
    }
    # 1. Check the restart payload carries no class array.
    case = case_2d(n_time=8)
    num = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    init = make_state(np.linspace(4.0, 5.0, 8), np.linspace(4.0, 5.0, 8))
    st_pay = stats_for(sec, case, tmp_path, n_particles=8, planned_steps=6,
                       numerics=num, output_path=str(tmp_path / "pay.zarr"))
    run(case, init, num, n_steps=3, stats=st_pay)
    payload = st_pay.commit(2)
    for grp_name, arrs in payload["arrays"].items():
        for aname in arrs:
            assert "class" not in aname.lower(), (grp_name, aname)

    # 2. Uncut run vs two legs via the leg driver merged with --kind legs.
    yaml_path = case_2d_yaml(tmp_path / "case", n_particles=8, n_steps=6, statistics=sec)
    from kelp.core.config import load_config

    cfg = load_config(str(yaml_path))
    ref_store = tmp_path / "uncut.zarr"
    cfg = dataclasses.replace(
        cfg, statistics=dataclasses.replace(cfg.statistics, output_path=str(ref_store)))
    run_tracking(cfg, verbose=False)

    seg_dir = tmp_path / "segments"
    rst_dir = tmp_path / "restarts"
    exec_driver(yaml_path, seg_dir, rst_dir, every=3)
    leg_stores = sorted(seg_dir.glob("stats_*.zarr"),
                        key=lambda p: int(p.stem.split("_")[1]))
    assert len(leg_stores) == 2
    merged = tmp_path / "merged_legs.zarr"
    concat_statistics([str(p) for p in leg_stores], str(merged), kind="legs")

    ds_ref = open_statistics(str(ref_store)).items["c"]
    ds_m = open_statistics(str(merged)).items["c"]
    np.testing.assert_array_equal(ds_m["count"].values, ds_ref["count"].values)
    np.testing.assert_array_equal(ds_m["outside"].values, ds_ref["outside"].values)
    np.testing.assert_array_equal(ds_m["class"].values, ds_ref["class"].values)
