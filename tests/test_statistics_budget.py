"""Tests for the ``budget`` statistics item (particle and mass budget by status)."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pytest
import xarray as xr

from kelp.core.config import BeachingConfig, DataConfig, NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from kelp.statistics.base import Accumulator, check_headroom
from kelp.statistics.clock import StatsClock, resolve_windows
from kelp.statistics.config import WindowSpec
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.statistics.store import read_generation
from kelp.statistics.weights import resolve_weights
from kelp.writers import load_restart
from tests import _stats_synth as synth
from tests._stats_tracks import drive

_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)

_STATUSES = ["not_released", "alive", "beached", "outside"]


def _groups_file(tmp_path: Path, particle, job, group, *, name: str = "groups.nc",
                 var: str = "group") -> Path:
    """Write a minimal NetCDF groups file with ``group_values`` metadata."""
    p = np.asarray(particle, dtype=np.int64)
    g = np.asarray(group, dtype=np.int32)
    j = np.asarray(job, dtype=np.int64)
    vals = np.unique(g)
    ds = xr.Dataset(
        {"particle": ("row", p), "job": ("row", j), var: ("row", g)},
        attrs={"group_values": vals},
    )
    path = Path(tmp_path) / name
    ds.to_netcdf(path)
    return path


def _delayed_state(lon, lat, release_step):
    """Initial state with ``NOT_RELEASED`` wherever ``release_step > 0``."""
    rs = np.asarray(release_step, dtype=np.int32)
    init = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    return init.replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(init.status.dtype),
    )


def _budget_section(
    *,
    by=("window",),
    window_spec: Optional[Dict[str, Any]] = None,
    item_opts: Optional[Dict[str, Any]] = None,
    extra_top: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Minimal statistics section holding one ``budget`` item named ``mass``."""
    item: Dict[str, Any] = {
        "name": "mass",
        "type": "budget",
        "by": list(by),
        "window": "day",
    }
    if item_opts:
        item.update(item_opts)
    sec: Dict[str, Any] = {
        "windows": {"day": window_spec or {"every": "1D"}},
        "items": [item],
    }
    if extra_top:
        sec.update(extra_top)
    return sec


# ---------------------------------------------------------------------------
# Row-sum identity, status semantics, sampling and weighting
# ---------------------------------------------------------------------------

def test_row_sum_is_particles_times_sampled_step_ends(tmp_path):
    """Six particles (two delayed, one never released), beaching on, 30 hourly
    steps, daily windows, ``by: [window, cohort]`` with one particle outside
    every release label box (``no_cohort``)."""
    case = synth.case_2d(n_time=34, u=0.5, calendar="proleptic_gregorian")
    beach = BeachingConfig(
        enabled=True, criteria=["stochastic"], t_beach=10800.0,
        resuspension="stochastic", t_resuspend=14400.0, seed=4242,
    )
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True,
                              beaching=beach)
    # Particle 5 starts outside the label boxes (lon 6.75 -> no cohort);
    # particle 4 starts near the eastern edge so it leaves the mesh (OUTSIDE);
    # particles 2 and 3 are delayed; particle 1 is never released (step 100 > 30).
    lon = np.array([4.0, 4.2, 4.4, 4.6, 6.85, 6.2])
    lat = np.array([4.5, 4.8, 5.0, 5.2, 5.0, 5.5])
    rel = np.array([0, 100, 6, 15, 0, 0], dtype=np.int32)
    init = _delayed_state(lon, lat, rel)

    sec = _budget_section(
        by=("window", "cohort"),
        extra_top={
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
            "labels": {
                "reg": {
                    "grid": "g",
                    "boxes": {
                        "west": [3.0, 5.5, 3.0, 7.0],
                        "east": [6.5, 7.0, 3.0, 7.0],
                    },
                },
            },
            "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        },
    )
    store = tmp_path / "budget.zarr"
    stats = synth.stats_for(sec, case, tmp_path, n_particles=6, planned_steps=30,
                            numerics=numerics, output_path=str(store))
    synth.run(case, init, numerics, n_steps=30, stats=stats)

    res = open_statistics(str(store))
    ds = res.items["mass"]
    assert ds["count"].dims == ("window", "cohort", "status")
    assert ds["no_cohort"].dims == ("window", "status")
    assert ds["outside"].dims == ()
    assert ds["status"].values.tolist() == _STATUSES
    assert ds.attrs["measure"] == "particles at sampled step ends"
    assert ds.attrs["every_steps"] == 1
    assert "sample_phase" not in ds.attrs

    total = ds["count"].sum(["status", "cohort"]) + ds["no_cohort"].sum("status")
    np.testing.assert_array_equal(total.values, 6 * ds["steps_in_window"].values)
    assert int(ds["outside"]) == 0
    assert int(ds["no_cohort"].sum()) == 30
    assert int(ds["count"].sel(status="not_released").sum()) > 0
    assert int(ds["count"].sel(status="alive").sum()) > 0
    assert int(ds["count"].sel(status="beached").sum()) > 0
    assert int(ds["count"].sel(status="outside").sum()) > 0


def test_status_is_the_post_hook_status(tmp_path):
    """Hand-driven single particle with post-hook statuses A A B B A O over six
    one-day steps: each step end lands in its post-hook status bin."""
    sec = _budget_section(by=("window",), window_spec={"every_days": 1.0})
    stats, init = synth.hand_set(
        tmp_path, sec, lon=[5.0], lat=[5.0], release=[0], n_steps=6, dt=86400.0,
        output_path=str(tmp_path / "post.zarr"),
    )
    seq = [_ALIVE, _ALIVE, _BEACHED, _BEACHED, _ALIVE, _OUTSIDE]
    drive(stats, init, [([5.0], [5.0], [s]) for s in seq])
    stats.commit(5)

    ds = open_statistics(str(tmp_path / "post.zarr")).items["mass"]
    want = np.array([
        [0, 1, 0, 0],  # step 0: alive
        [0, 1, 0, 0],  # step 1: alive
        [0, 0, 1, 0],  # step 2: beached
        [0, 0, 1, 0],  # step 3: beached
        [0, 1, 0, 0],  # step 4: alive
        [0, 0, 0, 1],  # step 5: outside
    ], dtype=np.int64)
    np.testing.assert_array_equal(ds["count"].values, want)
    assert int(ds["outside"]) == 0


def test_not_released_particles_are_counted(tmp_path):
    """A particle whose release step exceeds the run stays ``not_released`` and
    accounts for all sampled step ends in its ``not_released`` slice."""
    sec = _budget_section(
        by=("window", "cohort"),
        window_spec={"every_days": 0.5},
        extra_top={"cohorts": {"by": ["release_time"]}},
    )
    stats, init = synth.hand_set(
        tmp_path, sec, lon=[4.5, 5.0], lat=[5.0, 5.0], release=[0, 100], n_steps=24, dt=3600.0,
        output_path=str(tmp_path / "not_rel.zarr"),
    )
    drive(stats, init, [([4.5, 5.0], [5.0, 5.0], [_ALIVE, _NOT_RELEASED]) for _ in range(24)])
    stats.commit(23)

    ds = open_statistics(str(tmp_path / "not_rel.zarr")).items["mass"]
    # Cohort 1 is the never-released particle (release_step = 100)
    assert ds["release_step"].values.tolist() == [0, 100]
    nr = ds["count"].isel(cohort=1).sel(status="not_released").values
    np.testing.assert_array_equal(nr, ds["steps_in_window"].values)
    np.testing.assert_array_equal(
        ds["count"].sum(["cohort", "status"]).values,
        2 * ds["steps_in_window"].values,
    )


def test_every_steps_and_its_phase(tmp_path):
    """``every_steps: 6`` counts only sampled step ends, records ``sample_phase``,
    and two jobs with equal phases merge by addition."""
    case = synth.case_2d(n_time=48, u=0.3, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    lon = np.array([4.0, 4.5, 5.0, 5.5, 6.0, 6.5])
    lat = np.full(6, 5.0)
    init = _delayed_state(lon, lat, [0, 0, 5, 10, 0, 100])

    sec0 = _budget_section(
        by=("window",),
        item_opts={"every_steps": 6, "every_steps_origin": synth.T0},
        extra_top={"job": 0, "headroom": {"particles": 20, "steps": 60}},
    )
    store0 = tmp_path / "job0.zarr"
    stats0 = synth.stats_for(sec0, case, tmp_path, n_particles=6, planned_steps=30,
                             numerics=numerics, output_path=str(store0))
    synth.run(case, init, numerics, n_steps=30, stats=stats0)

    ds0 = open_statistics(str(store0)).items["mass"]
    assert ds0.attrs["every_steps"] == 6
    assert ds0.attrs["sample_phase"] == 0
    np.testing.assert_array_equal(ds0["count"].sum("status").values,
                                  6 * ds0["steps_in_window"].values)
    assert int(ds0["steps_in_window"].sum()) == 5  # steps 5, 11, 17, 23, 29

    # Job 1 starts 12 hours (= 2 * 6 steps) later -> same sampling phase on the grid
    sec1 = _budget_section(
        by=("window",),
        item_opts={"every_steps": 6, "every_steps_origin": synth.T0},
        extra_top={"job": 1, "headroom": {"particles": 20, "steps": 60}},
    )
    store1 = tmp_path / "job1.zarr"
    stats1 = synth.stats_for(sec1, case, tmp_path, n_particles=6, planned_steps=24,
                             numerics=numerics, output_path=str(store1))
    synth.run(case, init, numerics, n_steps=24, stats=stats1, sim_time_start=12 * 3600.0)

    ds1 = open_statistics(str(store1)).items["mass"]
    assert ds1.attrs["sample_phase"] == 0
    assert int(ds1["steps_in_window"].sum()) == 4  # steps 5, 11, 17, 23 of job 1

    merged = tmp_path / "jobs.zarr"
    concat_statistics([str(store0), str(store1)], str(merged), kind="jobs")
    dm = open_statistics(str(merged)).items["mass"]
    # Union of windows: each job's counts add on matching window keys
    w_all = dm["window"].values
    want = np.zeros_like(dm["count"].values)
    for ds_j in (ds0, ds1):
        idx = np.searchsorted(w_all, ds_j["window"].values)
        want[idx] += ds_j["count"].values
    np.testing.assert_array_equal(dm["count"].values, want)
    # Merged steps_in_window is the union of sampled step ends on the common grid:
    # job 0 covers 5, 11, 17, 23, 29; job 1 (rebase 12) covers 17, 23, 29, 35 -> 6 unique
    assert int(dm["steps_in_window"].sum()) == 6


def test_weighted_budget(tmp_path):
    """With ``weighted: true``, ``weight`` and ``no_cohort_weight`` sum to
    ``sum(q_p) * quantum * steps_in_window`` per window (exact in raw int64)."""
    case = synth.case_2d(n_time=30, u=0.3, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    lon = np.array([4.0, 4.5, 5.0, 6.2])
    lat = np.full(4, 5.0)
    init = _delayed_state(lon, lat, [0, 5, 100, 0])
    weights = np.array([1.2, 2.5, 0.3, 4.0], dtype=np.float64)

    sec = _budget_section(
        by=("window", "cohort"),
        item_opts={"weighted": True},
        extra_top={
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
            "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 5.5, 3.0, 7.0]}}},
            "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
            "weights": {"quantum": 0.1, "units": "kg"},
        },
    )
    store = tmp_path / "weighted.zarr"
    stats = synth.stats_for(sec, case, tmp_path, n_particles=4, planned_steps=26,
                            numerics=numerics, output_path=str(store),
                            particle_weights=weights)
    synth.run(case, init, numerics, n_steps=26, stats=stats)

    pw = resolve_weights(stats.cfg.weights, weights, n_particles=4)
    sum_q = int(pw.q.sum())
    assert sum_q == 80  # 12 + 25 + 3 + 40

    # Raw int64 equality (exact)
    raw = read_generation(str(store))["dense"]["mass"]
    w_raw = raw["weight"][0].sum(axis=(1, 2)) + raw["no_cohort_weight"][0].sum(axis=1)
    ds = open_statistics(str(store)).items["mass"]
    np.testing.assert_array_equal(w_raw, sum_q * ds["steps_in_window"].values)

    # Decoded float64 and units
    assert ds["weight"].attrs.get("units") == "kg"
    assert ds["no_cohort_weight"].attrs.get("units") == "kg"
    assert ds["outside_weight"].attrs.get("units") == "kg"
    tot_w = ds["weight"].sum(["cohort", "status"]) + ds["no_cohort_weight"].sum("status")
    np.testing.assert_allclose(tot_w.values, sum_q * 0.1 * ds["steps_in_window"].values, rtol=0,
                               atol=1e-12)
    assert float(ds["outside_weight"]) == 0.0


def test_step_ends_before_a_fixed_window_origin_go_to_outside(tmp_path):
    """When ``view.window_end`` returns ``-1`` (step ends before the resolved
    window range starting at a fixed origin), all ``P`` particles go to
    ``outside`` and never reach ``no_cohort`` or ``count``."""
    case = synth.case_2d(n_time=4, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    # 4 particles: particle 3 starts outside box "west" -> cohort -1
    lon = np.array([4.0, 4.5, 5.0, 6.2])
    lat = np.full(4, 5.0)
    init = _delayed_state(lon, lat, [0, 0, 100, 0])
    weights = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)

    origin = "2001-02-01T01:00"  # 25 h after T0: step ends g=0..23 are strictly before origin
    sec = _budget_section(
        by=("window", "cohort"),
        window_spec={"every_days": 1.0, "origin": origin},
        item_opts={"weighted": True},
        extra_top={
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
            "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 5.5, 3.0, 7.0]}}},
            "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
            "weights": {"quantum": 0.5, "units": "kg"},
        },
    )
    store = tmp_path / "early.zarr"
    stats = synth.stats_for(sec, case, tmp_path, n_particles=4, planned_steps=72,
                            numerics=numerics, output_path=str(store),
                            particle_weights=weights)
    epoch = ("seconds since 2001-01-31 00:00:00", "proleptic_gregorian")
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics,
                t_g0=0.0, on_axis=True, epoch=epoch, dt=3600.0, direction=1,
                start_step_i=0, n_steps=72, particle_offset=0, realization_id=0)
    # Restrict the window table to keys >= 0 (from origin onwards: g = 25..71 -> keys [0, 1]),
    # so step ends g = 0..23 before origin have view.window_end == -1.
    wspec = stats.inputs.window_specs["day"]
    win_from_origin = resolve_windows(wspec, stats.ctx.clock, 25, 71)
    assert win_from_origin.keys.tolist() == [0, 1]
    stats.ctx.windows = {"day": win_from_origin}
    stats.item("mass").start(stats.ctx, None)

    step_status = [_ALIVE, _ALIVE, _NOT_RELEASED, _ALIVE]
    drive(stats, init, [(lon, lat, step_status) for _ in range(24)], start_step=0)
    mid = stats.item("mass").commit()
    assert int(mid["outside"].data) == 24 * 4
    assert int(mid["outside_weight"].data) == 24 * 20  # sum(q_p) = 2 + 4 + 6 + 8 = 20
    assert int(mid["count"].data.sum()) == 0
    assert int(mid["no_cohort"].data.sum()) == 0
    assert int(mid["no_cohort_weight"].data.sum()) == 0

    drive(stats, init, [(lon, lat, step_status) for _ in range(48)], start_step=24)
    stats.commit(71)

    ds = open_statistics(str(store)).items["mass"]
    assert ds["window"].values.tolist() == [0, 1]
    assert int(ds["outside"]) == 24 * 4
    assert float(ds["outside_weight"]) == pytest.approx(24 * 10.0)
    np.testing.assert_array_equal(
        ds["count"].sum(["cohort", "status"]).values + ds["no_cohort"].sum("status").values,
        4 * ds["steps_in_window"].values,
    )
    # Last window's no_cohort holds only that window's 24 step ends (not index -1)
    assert int(ds["no_cohort"].isel(window=-1).sum("status")) == 24
    assert int(ds["no_cohort"].isel(window=0).sum("status")) == 24


def test_dims_follow_the_order_of_by(tmp_path):
    """``by: [cohort, window]`` gives ``count`` dims ``("cohort", "window", "status")``
    while ``no_cohort`` keeps ``("window", "status")``."""
    sec = _budget_section(
        by=("cohort", "window"),
        window_spec={"every_days": 0.5},
        extra_top={"cohorts": {"by": ["release_time"]}},
    )
    stats, init = synth.hand_set(
        tmp_path, sec, lon=[4.5, 5.0], lat=[5.0, 5.0], release=[0, 6], n_steps=24, dt=3600.0,
        output_path=str(tmp_path / "order.zarr"),
    )
    drive(stats, init, [([4.5, 5.0], [5.0, 5.0], [_ALIVE, _NOT_RELEASED if g < 6 else _ALIVE])
                        for g in range(24)])
    stats.commit(23)

    ds = open_statistics(str(tmp_path / "order.zarr")).items["mass"]
    assert ds["count"].dims == ("cohort", "window", "status")
    assert ds["no_cohort"].dims == ("window", "status")
    assert ds["outside"].dims == ()
    np.testing.assert_array_equal(
        ds["count"].sum(["cohort", "status"]).values,
        2 * ds["steps_in_window"].values,
    )


# ---------------------------------------------------------------------------
# Headroom accumulators and step bounds
# ---------------------------------------------------------------------------

def test_no_cohort_is_in_the_headroom(tmp_path):
    """``accumulators_for`` lists ``count``, ``no_cohort`` (when ``cohort`` in
    ``by``), ``outside`` and their weight twins when weighted."""
    case = synth.case_2d(n_time=4, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1,
                       units="seconds since 2001-01-31 00:00:00",
                       calendar="proleptic_gregorian")

    # With cohort, unweighted
    sec_c = _budget_section(
        by=("window", "cohort"),
        extra_top={"cohorts": {"by": ["release_time"]}},
    )
    item_c = synth.stats_for(sec_c, case, tmp_path, n_particles=2, planned_steps=4,
                             numerics=numerics).item("mass")
    accs_c = item_c.accumulators_for(1, clock, 1000, {})
    assert {a.name: (a.multiplicity, a.max_term, a.step_bound) for a in accs_c} == {
        "count": (1, 1, 25),
        "no_cohort": (1, 1, 25),
        "outside": (1, 1, None),
    }

    # With cohort, weighted
    sec_w = _budget_section(
        by=("window", "cohort"),
        item_opts={"weighted": True},
        extra_top={
            "cohorts": {"by": ["release_time"]},
            "weights": {"quantum": 0.1},
        },
    )
    item_w = synth.stats_for(sec_w, case, tmp_path, n_particles=2, planned_steps=4,
                             numerics=numerics,
                             particle_weights=np.array([1.0, 2.0])).item("mass")
    accs_w = item_w.accumulators_for(20, clock, 1000, {})
    assert {a.name: (a.multiplicity, a.max_term, a.step_bound) for a in accs_w} == {
        "count": (1, 1, 25),
        "no_cohort": (1, 1, 25),
        "outside": (1, 1, None),
        "weight": (1, 20, 25),
        "no_cohort_weight": (1, 20, 25),
        "outside_weight": (1, 20, None),
    }

    # Without cohort: no no_cohort accumulator
    sec_plain = _budget_section(by=("window",))
    item_plain = synth.stats_for(sec_plain, case, tmp_path, n_particles=2, planned_steps=4,
                                 numerics=numerics).item("mass")
    accs_plain = item_plain.accumulators_for(1, clock, 1000, {})
    assert [a.name for a in accs_plain] == ["count", "outside"]


def test_headroom_uses_the_window_bound(tmp_path):
    """A scope that the unbounded accumulator refuses passes on ``count`` and
    ``no_cohort`` with daily windows; ``every_steps`` tightens the bound when
    smaller."""
    case = synth.case_2d(n_time=4, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    clock = StatsClock(t_g0=0.0, dt=3600.0, direction=1,
                       units="seconds since 2001-01-31 00:00:00",
                       calendar="proleptic_gregorian")

    sec = _budget_section(
        by=("window", "cohort"),
        extra_top={"cohorts": {"by": ["release_time"]}},
    )
    item = synth.stats_for(sec, case, tmp_path, n_particles=2, planned_steps=4,
                           numerics=numerics).item("mass")

    # Unbounded accumulators fail at 2**40 * 2**23 == 2**63
    with pytest.raises(ValueError, match=r"statistics item 'mass'.*'count'"):
        check_headroom([("mass", a) for a in item.accumulators()],
                       run_particles=2, run_steps=4,
                       scope_particles=2 ** 40, scope_steps=2 ** 23)

    # With window step_bound (25), count and no_cohort pass at 2**40 * 2**23
    accs = item.accumulators_for(1, clock, 2 ** 23, {})
    bounded = [("mass", a) for a in accs if not a.name.startswith("outside")]
    check_headroom(bounded, run_particles=2, run_steps=4,
                   scope_particles=2 ** 40, scope_steps=2 ** 23)
    # outside retains step_bound=None
    (out_acc,) = [a for a in accs if a.name == "outside"]
    assert out_acc.step_bound is None

    # Monthly window (bound 745) with every_steps=24 over 1000 steps (bound 43 < 745)
    sec_m = _budget_section(
        by=("window",),
        window_spec={"every": "1M"},
        item_opts={"every_steps": 24},
    )
    item_m = synth.stats_for(sec_m, case, tmp_path, n_particles=2, planned_steps=4,
                             numerics=numerics).item("mass")
    accs_m = {a.name: a for a in item_m.accumulators_for(1, clock, 1000, {})}
    assert accs_m["count"].step_bound == 43  # ceil(1000 / 24) + 1 = 43 < 745
    assert accs_m["outside"].step_bound is None


# ---------------------------------------------------------------------------
# Hash classes and groups
# ---------------------------------------------------------------------------

def test_budget_by_class_and_cohort(tmp_path):
    """``by: [window, cohort, class]`` has dims ``("window", "cohort", "class",
    "status")`` and summing over ``class`` matches the item without ``class``."""
    case = synth.case_2d(n_time=30, u=0.3, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    lon = np.linspace(4.0, 5.5, 8)
    lat = np.full(8, 5.0)
    init = _delayed_state(lon, lat, [0, 0, 0, 0, 6, 6, 6, 100])

    sec = {
        "windows": {"day": {"every": "1D"}},
        "cohorts": {"by": ["release_time"]},
        "classes": {"count": 4, "seed": 11},
        "items": [
            {"name": "by_cls", "type": "budget", "by": ["window", "cohort", "class"],
             "window": "day"},
            {"name": "plain", "type": "budget", "by": ["window", "cohort"], "window": "day"},
        ],
    }
    store = tmp_path / "cls.zarr"
    stats = synth.stats_for(sec, case, tmp_path, n_particles=8, planned_steps=26,
                            numerics=numerics, output_path=str(store))
    synth.run(case, init, numerics, n_steps=26, stats=stats)

    res = open_statistics(str(store))
    dc = res.items["by_cls"]
    dp = res.items["plain"]
    assert dc["count"].dims == ("window", "cohort", "class", "status")
    assert dc["class"].values.tolist() == [0, 1, 2, 3]
    np.testing.assert_array_equal(dc["count"].sum("class").values, dp["count"].values)


def test_budget_by_group(tmp_path):
    """A groups file of three values ``[0, 1, 2]`` produces ``count`` with
    coordinate ``[0, 1, 2]`` whose sum over ``group`` equals the item without
    ``group``."""
    case = synth.case_2d(n_time=30, u=0.3, calendar="proleptic_gregorian")
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    lon = np.linspace(4.0, 5.5, 6)
    lat = np.full(6, 5.0)
    init = _delayed_state(lon, lat, [0, 0, 4, 4, 100, 0])
    gfile = _groups_file(tmp_path, np.arange(6), np.zeros(6, dtype=np.int64),
                         [0, 1, 2, 0, 1, 2])

    sec = {
        "windows": {"day": {"every": "1D"}},
        "groups": {"file": str(gfile), "var": "group"},
        "items": [
            {"name": "by_grp", "type": "budget", "by": ["window", "group"], "window": "day"},
            {"name": "plain", "type": "budget", "by": ["window"], "window": "day"},
        ],
    }
    store = tmp_path / "grp.zarr"
    stats = synth.stats_for(sec, case, tmp_path, n_particles=6, planned_steps=26,
                            numerics=numerics, output_path=str(store))
    synth.run(case, init, numerics, n_steps=26, stats=stats)

    res = open_statistics(str(store))
    dg = res.items["by_grp"]
    dp = res.items["plain"]
    assert dg["count"].dims == ("window", "group", "status")
    assert dg["group"].values.tolist() == [0, 1, 2]
    np.testing.assert_array_equal(dg["count"].sum("group").values, dp["count"].values)


# ---------------------------------------------------------------------------
# Legs and shards merges
# ---------------------------------------------------------------------------

def test_budget_in_two_legs_and_three_shards(tmp_path):
    """Two legs and three shards merged equal the uncut single run."""
    case = synth.case_2d(n_time=34, u=0.5, calendar="proleptic_gregorian")
    beach = BeachingConfig(
        enabled=True, criteria=["stochastic"], t_beach=10800.0,
        resuspension="stochastic", t_resuspend=14400.0, seed=4242,
    )
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True,
                              beaching=beach)
    lon = np.array([4.0, 4.2, 4.4, 4.6, 6.85, 6.2])
    lat = np.array([4.5, 4.8, 5.0, 5.2, 5.0, 5.5])
    rel = np.array([0, 100, 6, 15, 0, 0], dtype=np.int32)
    weights = np.array([1.0, 2.0, 0.5, 1.5, 3.0, 2.5], dtype=np.float64)
    init = _delayed_state(lon, lat, rel)

    sec = _budget_section(
        by=("window", "cohort", "class"),
        item_opts={"weighted": True},
        extra_top={
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
            "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 5.5, 3.0, 7.0]}}},
            "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
            "classes": {"count": 3, "seed": 5},
            "weights": {"quantum": 0.5, "units": "kg"},
            "headroom": {"particles": 100, "steps": 100},
        },
    )

    # Single uncut run
    single = tmp_path / "single.zarr"
    stats_s = synth.stats_for(sec, case, tmp_path, n_particles=6, planned_steps=30,
                              numerics=numerics, output_path=str(single),
                              particle_weights=weights)
    synth.run(case, init, numerics, n_steps=30, stats=stats_s)
    want = open_statistics(str(single)).items["mass"]

    # Two legs: 14 steps + 16 steps
    leg1_store = tmp_path / "leg1.zarr"
    leg1_traj = tmp_path / "leg1.nc"
    leg1_rst = tmp_path / "leg1_restart.nc"
    stats_l1 = synth.stats_for(sec, case, tmp_path, n_particles=6, planned_steps=30,
                               numerics=numerics, output_path=str(leg1_store),
                               particle_weights=weights)
    synth.run(case, init, numerics, n_steps=14, stats=stats_l1, path=leg1_traj,
              checkpoint_freq=14, restart_path=str(leg1_rst))
    st_rst = load_restart(str(leg1_rst))

    leg2_store = tmp_path / "leg2.zarr"
    stats_l2 = synth.stats_for(sec, case, tmp_path, n_particles=6, planned_steps=30,
                               numerics=numerics, output_path=str(leg2_store),
                               particle_weights=weights, start_step_i=14,
                               restart=st_rst["statistics"])
    synth.run(case, st_rst["state"], numerics, n_steps=16, stats=stats_l2,
              sim_time_start=14 * 3600.0, start_step_i=14,
              wet_streak=st_rst.get("wet_streak"))

    legs_merged = tmp_path / "legs.zarr"
    concat_statistics([str(leg1_store), str(leg2_store)], str(legs_merged), kind="legs")
    got_legs = open_statistics(str(legs_merged)).items["mass"]

    # Three shards: [0, 2), [2, 4), [4, 6)
    shard_stores = []
    for k, (a, b) in enumerate(((0, 2), (2, 4), (4, 6))):
        s_store = tmp_path / f"shard_{k}.zarr"
        s_init = _delayed_state(lon[a:b], lat[a:b], rel[a:b])
        stats_k = synth.stats_for(sec, case, tmp_path, n_particles=b - a, planned_steps=30,
                                  numerics=numerics, output_path=str(s_store),
                                  particle_offset=a, data=DataConfig(particle_offset=a),
                                  particle_weights=weights[a:b])
        synth.run(case, s_init, numerics, n_steps=30, stats=stats_k, particle_offset=a)
        shard_stores.append(str(s_store))

    shards_merged = tmp_path / "shards.zarr"
    concat_statistics(shard_stores, str(shards_merged), kind="shards", expected_particles=6)
    got_shards = open_statistics(str(shards_merged)).items["mass"]

    for label, got in (("legs", got_legs), ("shards", got_shards)):
        for var in ("count", "no_cohort", "outside", "weight", "no_cohort_weight",
                    "outside_weight", "steps_in_window"):
            np.testing.assert_array_equal(got[var].values, want[var].values,
                                          err_msg=f"{label}: {var}")


def test_budget_parallel_scatter_and_info_lines(tmp_path):
    """Above the parallel ``scatter_add`` threshold (P = 3000), counts and
    weights match the direct bincount reference, and ``info_lines`` reports
    the item's bins and bytes."""
    from kelp.statistics.config import info_lines

    n_p = 3000
    rng = np.random.default_rng(19)
    lon = rng.uniform(3.5, 6.5, size=n_p)
    lat = rng.uniform(3.5, 6.5, size=n_p)
    rel = rng.choice(np.array([0, 2, 100], dtype=np.int32), size=n_p)
    weights = rng.integers(1, 10, size=n_p).astype(np.float64) * 0.5

    sec = _budget_section(
        by=("window", "cohort", "class"),
        window_spec={"every_days": 1.0},
        item_opts={"weighted": True},
        extra_top={
            "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
            "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 5.5, 3.0, 7.0]}}},
            "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
            "classes": {"count": 4, "seed": 9},
            "weights": {"quantum": 0.5, "units": "kg"},
            "headroom": {"particles": 5000, "steps": 100},
        },
    )
    store = tmp_path / "par.zarr"
    stats, init = synth.hand_set(
        tmp_path, sec, lon=lon, lat=lat, release=rel, n_steps=4, dt=86400.0,
        output_path=str(store), particle_weights=weights,
    )
    statuses = [
        np.where(rel > g, _NOT_RELEASED,
                 rng.choice(np.array([_ALIVE, _BEACHED, _OUTSIDE], dtype=np.int8), size=n_p))
        for g in range(4)
    ]
    drive(stats, init, [(lon, lat, st) for st in statuses])
    stats.commit(3)

    ds = open_statistics(str(store)).items["mass"]
    total = ds["count"].sum(["cohort", "class", "status"]) + ds["no_cohort"].sum("status")
    np.testing.assert_array_equal(total.values, np.full(4, n_p, dtype=np.int64))
    w_total = (ds["weight"].sum(["cohort", "class", "status"])
               + ds["no_cohort_weight"].sum("status"))
    np.testing.assert_allclose(w_total.values, np.full(4, float(weights.sum())), rtol=0, atol=1e-12)

    cfg_sec = _budget_section(
        by=("window", "class"),
        window_spec={"every_days": 1.0},
        extra_top={"classes": {"count": 4, "seed": 9}},
    )
    cfg = synth.case_2d_config(tmp_path / "info_case", n_particles=6, n_steps=24,
                               statistics=cfg_sec)
    case = synth.case_2d(n_time=26, calendar="proleptic_gregorian")
    lines = info_lines(cfg, case.ds)
    assert any("item mass (budget, by [window, class]):" in line and "bins" in line
               for line in lines)

