"""In-run statistics: the ``counts`` and ``failures`` items.

Every expected number is recomputed from the every-step trajectory records
of the same configuration (``output_freq=1``): a record at step ``g`` holds
the post-hook status and position of that step, and the release state is
prepended for the first step's pre-step status.  The tests that pin which
steps are counted drive a set directly (``begin`` and ``update`` with a
resting state) and read the dense arrays after every step.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the counts and failures item types)
from kelp.core.config import BeachingConfig, NumericsConfig
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.statistics import clock as sclock
from kelp.statistics.base import Accumulator
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
TRANSITIONS = (("alive_to_beached", ALIVE, BEACHED), ("alive_to_outside", ALIVE, OUTSIDE),
               ("beached_to_alive", BEACHED, ALIVE))
#: A lon-lat grid over the whole 2-D mesh, fine enough for particles to change cells.
MESH_GRID = {"lonlat": {"lon": [3.0, 7.0, 0.05], "lat": [3.0, 7.0, 0.05]}}


def _euler(**kw):
    return NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True, **kw)


def _state(lon, lat, z=None, **kw):
    st = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64),
                    None if z is None else np.asarray(z, dtype=np.float64))
    return st.replace(**kw) if kw else st


def _stats(case, tmp_path, section, *, n_particles, planned_steps, numerics, **kw):
    return synth.stats_for(section, case, tmp_path, n_particles=n_particles,
                           planned_steps=planned_steps, numerics=numerics, **kw)


def _dense(stats, name):
    """``{array name: numpy array}`` of an item's snapshot."""
    return {k: v.data for k, v in stats.item(name).commit().items()}


def _records(case, init, numerics, n_steps, **kw):
    """The every-step records of the configuration (``output_freq=1``)."""
    import dataclasses
    num = dataclasses.replace(numerics, output_freq=1)
    rec = synth.run(case, init, num, n_steps=n_steps, **kw)["record"].to_arrays()
    assert rec["status"].shape == (n_steps, init.n_particles)
    return rec


def _drive(stats, case, state, numerics, *, name, t_g0, n_steps, direction=1, epoch=None):
    """``begin`` and ``n_steps`` updates of a resting state; the steps whose
    update changed the item's total (count + outside).  ``epoch``: the
    ``(units, calendar)`` of the time axis (None: an axis without calendar)."""
    stats.begin(mesh=case.mesh, state=state, mode=case.mode, numerics=numerics, t_g0=t_g0,
                on_axis=True, epoch=epoch, dt=float(numerics.dt), direction=direction,
                start_step_i=0, n_steps=n_steps, particle_offset=0, realization_id=0)
    counted, before = [], 0
    for g in range(n_steps):
        stats.update(state, state, g)
        d = _dense(stats, name)
        total = int(d["count"].sum() + d["outside"].sum())
        if total != before:
            counted.append(g)
        before = total
    return counted


def _beaching_case(track_reason=True):
    """The case of ``tests/_gen_golden_3d.py::_beaching_resuspension_rk2``
    (forward): a shallow strip falls dry and rewets, particles near the east
    edge leave the mesh."""
    from tests._gen_golden_3d import RUN_DT, _init_state

    def depth(lon, lat):
        d = np.full(np.shape(lon), 90.0)
        d[(lon == 5.5) & (lat >= 4.5) & (lat <= 5.5)] = 1.0
        return d
    eta = [0.0, -0.45, -0.85, -0.85, -0.45, 0.0, 0.3, 0.0]
    case = synth.case_3d(n_time=len(eta), eta=eta, depth=depth)
    lon = np.concatenate([np.repeat([5.22, 5.3, 5.45, 5.6], 3),
                          np.repeat([4.3, 4.7], 4), [5.97, 5.985] * 2])
    lat = np.concatenate([np.tile([4.6, 5.0, 5.4], 4),
                          np.tile([4.3, 4.8, 5.2, 5.7], 2), [4.4, 4.4, 5.6, 5.6]])
    z = np.concatenate([np.tile([0.2, 0.5, 0.8], 4),
                        np.tile([5.0, 30.0, 60.0, 85.0], 2), [20.0] * 4])
    beach = BeachingConfig(
        enabled=True, criteria=["depth", "stochastic"], depth_min=0.3, use_eta=True,
        t_beach=10800.0, resuspension="auto_or_stochastic", t_resuspend=7200.0,
        min_wet_steps=1, seed=4242)
    numerics = NumericsConfig(dt=RUN_DT, integrator="rk2", uv_interp="barycentric",
                              w_interp="barycentric", temporal_interp=True, beaching=beach)
    init = _init_state(case.mesh, lon, lat, z)
    if not track_reason:
        init = init.replace(failure_reason=None)
    return case, init, numerics, 14


def _transitions(init_status, status):
    """``(T, P)`` transition index per record (-1: none), with the release
    state prepended as the first step's pre-step status."""
    prev = np.vstack([np.asarray(init_status)[None, :], status[:-1]])
    t = np.full(status.shape, -1, dtype=np.int64)
    for k, (_, a, b) in enumerate(TRANSITIONS):
        t[(prev == a) & (status == b)] = k
    return t


# ---------------------------------------------------------------------------
# counts
# ---------------------------------------------------------------------------

def test_counts_are_particle_steps(tmp_path):
    case = synth.case_2d(n_time=12)
    init = _state([3.6, 4.9, 6.2], [3.8, 5.03, 6.1])
    section = {"grids": {"g": MESH_GRID},
               "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}]}
    numerics = _euler(output_freq=24)
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=10, numerics=numerics)
    synth.run(case, init, numerics, n_steps=10, stats=stats)
    snap = stats.item("c").commit()
    assert snap["count"].dims == ("cell",) and snap["outside"].dims == ()
    assert snap["count"].data.dtype == np.int64 and snap["outside"].data.dtype == np.int64
    d = _dense(stats, "c")
    assert int(d["count"].sum() + d["outside"]) == 30

    twin = _records(case, init, _euler(), 10)            # the twin run, every step recorded
    assert (twin["status"] == ALIVE).all()
    grid = stats.inputs.grids["g"]
    cells = grid.cell_of(twin["lon"], twin["lat"]).ravel()
    want = np.bincount(cells[cells >= 0], minlength=grid.n_cells)
    np.testing.assert_array_equal(d["count"], want)
    assert int(d["outside"]) == int(np.count_nonzero(cells < 0))
    assert np.count_nonzero(want) > 3                    # the particles change cells
    np.testing.assert_array_equal(stats.item("c").coords()["cell_lon"], grid.centres()[0])


def test_multilayer_counts_preserve_weighted_outside(tmp_path):
    import xarray as xr

    lon = np.arange(3.25, 7.0, 0.5)
    layers = np.array([[0, 1, -1, 1, 2, -1, 0, 2],
                       [2, 0, 0, -1, 1, 2, -1, -1]], dtype=np.int16)
    maps = np.broadcast_to(layers[:, None, :], (2, lon.size, lon.size))
    xr.Dataset({"regions": (("layer", "lat", "lon"), maps)},
               coords={"lat": lon, "lon": lon}).to_netcdf(tmp_path / "regions.nc")
    section = {
        "grids": {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}},
        "labels": {"map": {"file": "regions.nc", "var": "regions", "grid": "g"}},
        "age_bins": {"a": {"every_days": 0.125, "max_days": 0.25}},
        "weights": {"quantum": 1.0},
        "items": [{"name": "c", "type": "counts", "by": ["age", "label"], "age_bins": "a",
                   "labels": "map", "weighted": True}],
    }
    weights = np.array([3, -9, 0, 21, -6, 8, 11, -7], dtype=np.float64)
    release = np.array([0, 8, 0, 0, 0, 0, 0, 0])
    stats, state = synth.hand_set(tmp_path, section, lon, np.full(lon.size, 5.25), release,
                                  n_steps=9, particle_weights=weights)
    stats.update(state, state, 0)
    stats.update(state, state, 6)
    dense = _dense(stats, "c")
    want = {name: np.zeros_like(values) for name, values in dense.items()}
    for age in (0, -1):
        for layer, row in enumerate(layers):
            for p in np.flatnonzero(release == 0):
                label = row[p]
                if label < 0 or age < 0:
                    want["outside"][layer] += 1
                    want["outside_weight"][layer] += int(weights[p])
                else:
                    want["count"][age, layer, label] += 1
                    want["weight"][age, layer, label] += int(weights[p])
    for name in want:
        np.testing.assert_array_equal(dense[name], want[name], err_msg=name)


def test_window_of_the_step_end(tmp_path):
    case = synth.case_2d(n_time=32, calendar="proleptic_gregorian")
    init = _state([3.5, 4.5, 5.5, 6.0], [4.0, 5.0, 6.0, 4.5])
    p = init.n_particles
    section = {"windows": {"daily": {"every": "1D"}},
               "items": [{"name": "c", "type": "counts", "by": ["window"], "window": "daily"}]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=p, planned_steps=30, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=30, stats=stats)["record"].to_arrays()
    assert (rec["status"] == ALIVE).all()
    d = _dense(stats, "c")
    # 2001-01-31: the steps ending 01:00 ... 23:00; the step ending at midnight is the new day's
    assert d["count"].tolist() == [23 * p, 7 * p]
    assert int(d["outside"]) == 0
    co = stats.item("c").coords()
    assert co["window"].tolist() == [20010131, 20010201]
    assert co["window_end"][0] == co["window_start"][1]


def test_outside_is_counted(tmp_path):
    case = synth.case_2d(n_time=10)
    init = _state([3.6, 4.3, 4.97, 5.5, 6.4], [3.9, 5.2, 4.4, 6.1, 5.0])
    section = {"grids": {"west": {"lonlat": {"lon": [3.0, 5.0, 0.25], "lat": [3.0, 7.0, 0.25]}}},
               "items": [{"name": "c", "type": "counts", "grid": "west", "by": ["cell"]}]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=5, planned_steps=8, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=8, stats=stats)["record"].to_arrays()
    alive = rec["status"] == ALIVE
    d = _dense(stats, "c")
    assert int(d["count"].sum() + d["outside"]) == int(alive.sum())
    assert int(d["outside"]) > 0
    assert int(d["outside"]) == int(np.count_nonzero(alive & (rec["lon"] >= 5.0)))


def _write_layered_labels(path):
    """Two label layers on the 0.5-degree grid over the mesh: layer 0 west 0 /
    east 1; layer 1 label 2 south of 5 N, no label north of it."""
    import xarray as xr
    centres = 3.25 + 0.5 * np.arange(8)
    lon, lat = np.meshgrid(centres, centres)
    layer0 = np.where(lon < 5.0, 0, 1)
    layer1 = np.where(lat < 5.0, 2, -1)
    xr.Dataset({"label": (("layer", "lat", "lon"), np.stack([layer0, layer1]).astype(np.int32))},
               coords={"lon": centres, "lat": centres}).to_netcdf(path)
    return str(path)


def test_layered_labels_add_once_per_layer(tmp_path):
    case = synth.case_2d(n_time=10)
    init = _state([3.6, 4.3, 4.97, 5.5, 6.4], [3.9, 5.2, 4.4, 6.1, 4.98])
    section = {"grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
               "labels": {"strips": {"grid": "g",
                                     "file": _write_layered_labels(tmp_path / "lab.nc"),
                                     "var": "label"}},
               "items": [{"name": "c", "type": "counts", "labels": "strips", "by": ["label"]}]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=5, planned_steps=8, numerics=numerics)
    item = stats.item("c")
    assert item.accumulators() == [Accumulator("count", 2, 1), Accumulator("outside", 2, 1)]
    rec = synth.run(case, init, numerics, n_steps=8, stats=stats)["record"].to_arrays()
    alive = rec["status"] == ALIVE
    snap = item.commit()
    assert snap["count"].dims == ("layer", "label") and snap["count"].data.shape == (2, 3)
    assert snap["outside"].dims == ("layer",)
    d = _dense(stats, "c")
    steps = int(alive.sum())
    for layer in range(2):
        assert int(d["count"][layer].sum() + d["outside"][layer]) == steps
    labels = stats.inputs.labels["strips"]
    lab = labels.at(stats.inputs.grids["g"].cell_of(rec["lon"][alive], rec["lat"][alive]))
    for layer in range(2):
        want = np.bincount(lab[layer][lab[layer] >= 0], minlength=3)
        np.testing.assert_array_equal(d["count"][layer], want)
        assert int(d["outside"][layer]) == int(np.count_nonzero(lab[layer] < 0))
    assert int(d["outside"][1]) > 0 and int(d["outside"][0]) == 0
    assert item.coords()["label"].tolist() == [0, 1, 2]
    assert "label_name" not in item.coords()


def test_status_option(tmp_path):
    case, init, numerics, n_steps = _beaching_case()
    section = {"items": [{"name": "a", "type": "counts", "by": []},
                         {"name": "ab", "type": "counts", "by": [],
                          "status": "alive_and_beached"}]}
    stats = _stats(case, tmp_path, section, n_particles=init.n_particles,
                   planned_steps=n_steps, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=n_steps, stats=stats)["record"].to_arrays()
    status = rec["status"]
    assert np.any(status == BEACHED), "the case must beach a particle"
    a, ab = _dense(stats, "a"), _dense(stats, "ab")
    assert int(a["count"]) == int(np.count_nonzero(status == ALIVE))
    assert int(ab["count"]) == int(np.count_nonzero((status == ALIVE) | (status == BEACHED)))
    assert int(ab["count"]) > int(a["count"])
    assert stats.item("a").attrs()["status"] == "alive"
    assert stats.item("ab").attrs()["status"] == "alive_and_beached"


def test_dormant_and_lost_are_not_counted(tmp_path):
    case = synth.case_2d(n_time=12, u=3.0)
    n = 10
    init = _state([4.0, 6.6, 3.5], [5.0, 5.0, 4.0],
                  release_step=np.array([5, 0, 0], dtype=np.int32),
                  status=np.array([NOT_RELEASED, ALIVE, ALIVE], dtype=np.int32))
    section = {"cohorts": {"by": ["release_time"]},
               "items": [{"name": "c", "type": "counts", "by": ["cohort"]}]}
    numerics = _euler()
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=n, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=n, stats=stats)["record"].to_arrays()
    status = rec["status"]
    lost_alive = int(np.count_nonzero(status[:, 1] == ALIVE))
    assert 0 < lost_alive < n and status[-1, 1] == OUTSIDE        # particle 1 leaves the mesh
    assert np.all(status[lost_alive:, 1] == OUTSIDE)
    assert stats.item("c").coords()["release_step"].tolist() == [0, 5]
    d = _dense(stats, "c")
    assert int(d["count"][1]) == n - 5                             # released at step 5
    assert int(d["count"][0]) == n + lost_alive                    # particle 2 + the lost one


@pytest.mark.parametrize("direction, t_g0, phase", [(1, 3600.0, 1), (-1, 8 * 3600.0, 2)])
def test_every_steps(direction, t_g0, phase, tmp_path):
    case = synth.case_2d(n_time=12)
    numerics = _euler()
    section = {"items": [{"name": "c", "type": "counts", "by": [], "every_steps": 3}]}
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=10, numerics=numerics)
    assert stats.item("c").sample_spec() == (3, None)
    counted = _drive(stats, case, _state([4.0, 5.0], [5.0, 5.0]), numerics, name="c",
                     t_g0=t_g0, n_steps=10, direction=direction)
    assert counted == [g for g in range(10) if sclock.sampled(g, 3, phase, direction)]
    assert counted == [1, 4, 7]
    assert int(_dense(stats, "c")["count"]) == 2 * 3
    attrs = stats.item("c").attrs()
    assert attrs["every_steps"] == 3 and attrs["sample_phase"] == phase
    assert attrs["measure"] == "particle-samples"


@pytest.mark.parametrize("direction, t_g0, phase, steps",
                         [(1, 0.0, 2, [0, 3, 6, 9]), (-1, 13 * 3600.0, 0, [2, 5, 8])])
def test_every_steps_origin(direction, t_g0, phase, steps, tmp_path):
    """An ISO ``every_steps_origin`` places the sampling grid on the calendar
    axis: the origin 01:00 is one step after the first record, so forward from
    00:00 k = -1 (phase 2) and backward from 13:00 k = 12 (phase 0); the
    default origin would give phase 0 and phase 1."""
    from kelp.readers import time_axis_epoch

    case = synth.case_2d(n_time=14, calendar="proleptic_gregorian")
    numerics = _euler()
    section = {"items": [{"name": "c", "type": "counts", "by": [], "every_steps": 3,
                          "every_steps_origin": "2001-01-31T01:00"}]}
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=10, numerics=numerics)
    assert stats.item("c").sample_spec() == (3, "2001-01-31T01:00:00")
    epoch = time_axis_epoch(case.ds)
    assert epoch == ("seconds since 2001-01-31 00:00:00", "proleptic_gregorian")
    counted = _drive(stats, case, _state([4.0, 5.0], [5.0, 5.0]), numerics, name="c",
                     t_g0=t_g0, n_steps=10, direction=direction, epoch=epoch)
    assert counted == [g for g in range(10) if sclock.sampled(g, 3, phase, direction)]
    assert counted == steps
    assert int(_dense(stats, "c")["count"]) == 2 * len(steps)
    attrs = stats.item("c").attrs()
    assert attrs["sample_phase"] == phase
    assert stats.plan.phases["c"] == phase                  # the phase preflight checked


def test_plain_counts_run_off_the_hour(tmp_path):
    case = synth.case_2d(n_time=12)
    numerics = _euler()
    init = _state([3.6, 4.5, 5.4], [4.0, 5.0, 6.0])
    start = float(case.file_times[0]) + 1800.0
    section = {"items": [{"name": "c", "type": "counts", "by": []}]}
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=8, numerics=numerics)
    assert stats.item("c").sample_spec() == (1, None)
    rec = synth.run(case, init, numerics, n_steps=8, stats=stats,
                    sim_time_start=start)["record"].to_arrays()
    assert (rec["status"] == ALIVE).all()
    assert stats.plan.clock.t_g0 == start
    d = _dense(stats, "c")
    assert int(d["count"] + d["outside"]) == 3 * 8
    attrs = stats.item("c").attrs()
    assert attrs["every_steps"] == 1 and "sample_phase" not in attrs
    assert attrs["measure"] == "particle-steps"
    assert attrs["min_follow_up_days"] is None and attrs["last_counted_g"] is None

    section = {"items": [{"name": "c", "type": "counts", "by": [], "every_steps": 2}]}
    stats = _stats(case, tmp_path, section, n_particles=3, planned_steps=8, numerics=numerics)
    with pytest.raises(ValueError, match=r"statistics\.items\[0\]\.every_steps: 2"):
        synth.run(case, init, numerics, n_steps=8, stats=stats, sim_time_start=start)
    assert stats.ctx is None


def test_min_follow_up(tmp_path):
    case = synth.case_2d(n_time=12)
    numerics = _euler()
    section = {"items": [{"name": "c", "type": "counts", "by": [], "min_follow_up_days": 1}]}
    stats = _stats(case, tmp_path, section, n_particles=1, planned_steps=48, numerics=numerics)
    counted = _drive(stats, case, _state([5.0], [5.0]), numerics, name="c", t_g0=0.0,
                     n_steps=48)
    assert counted == list(range(24))
    attrs = stats.item("c").attrs()
    assert attrs["last_counted_g"] == 23 and attrs["min_follow_up_days"] == 1.0


def test_age_axis(tmp_path):
    case = synth.case_2d(n_time=26)
    numerics = _euler()
    init = _state([3.6, 4.5, 5.4, 4.0], [4.0, 5.0, 6.0, 5.5],
                  release_step=np.array([0, 0, 0, 2], dtype=np.int32),
                  status=np.array([ALIVE, ALIVE, ALIVE, NOT_RELEASED], dtype=np.int32))
    section = {"age_bins": {"day": {"every_days": 1, "max_days": 2}},
               "items": [{"name": "c", "type": "counts", "by": ["age"], "age_bins": "day"}]}
    stats = _stats(case, tmp_path, section, n_particles=4, planned_steps=24, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=24, stats=stats)["record"].to_arrays()
    assert np.count_nonzero(rec["status"] == ALIVE) == 3 * 24 + 22
    d = _dense(stats, "c")
    # released at step 0: g = 0 ... 22 in bin 0, g = 23 (age exactly one day) in bin 1;
    # released at step 2: g = 2 ... 23 (ages 1 ... 22 h) all in bin 0
    assert d["count"].tolist() == [3 * 23 + 22, 3]
    co = stats.item("c").coords()
    assert co["age_lo_days"].tolist() == [0.0, 1.0] and co["age_hi_days"].tolist() == [1.0, 2.0]


def _numerics_3d():
    return NumericsConfig(dt=1800.0, integrator="euler", uv_interp="barycentric",
                          w_interp="barycentric", temporal_interp=True)


def test_cohort_axis_is_the_release(tmp_path):
    case = synth.case_3d(n_time=8)
    numerics = _numerics_3d()
    z0 = np.array([10.0, 30.0, 60.0, 10.0, 30.0, 60.0])
    init = _state([4.6, 4.8, 5.0, 5.2, 4.7, 4.9], [4.6, 5.0, 5.4, 4.8, 5.2, 4.7], z0)
    section = {"cohorts": {"by": ["release_depth"]},
               "items": [{"name": "c", "type": "counts", "by": ["cohort"]}]}
    stats = _stats(case, tmp_path, section, n_particles=6, planned_steps=12, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=12, stats=stats)["record"].to_arrays()
    alive = rec["status"] == ALIVE
    assert alive.all()
    assert np.all(np.abs(rec["z"][-1] - z0) > 0.5)                 # every particle moved vertically
    depths = np.unique(z0)
    cohort = np.searchsorted(depths, z0)                           # the release depth's cohort
    want = np.bincount(np.broadcast_to(cohort, alive.shape)[alive], minlength=depths.size)
    d = _dense(stats, "c")
    np.testing.assert_array_equal(d["count"], want)
    assert int(d["outside"]) == 0
    assert stats.item("c").coords()["release_depth"].tolist() == depths.tolist()


def test_dims_follow_by_and_bins_match_the_records(tmp_path):
    """Five keys in a scrambled order on a HEALPix grid: the dims follow
    ``by`` and every particle-step sits in the bin recomputed from its record."""
    case = synth.case_3d(n_time=8, calendar="proleptic_gregorian")
    numerics = _numerics_3d()
    z0 = np.array([5.0, 20.0, 45.0, 80.0, 20.0])
    init = _state([4.4, 4.8, 5.0, 5.3, 5.6], [4.6, 5.0, 5.4, 4.8, 5.2], z0,
                  release_step=np.array([0, 0, 3, 0, 5], dtype=np.int32),
                  status=np.array([ALIVE, ALIVE, NOT_RELEASED, ALIVE, NOT_RELEASED],
                                  dtype=np.int32))
    section = {"grids": {"hp": {"healpix": 64, "box": [3.5, 6.5, 3.5, 6.5]}},
               "depth_bins": {"d": [0.0, 15.0, 40.0, 70.0]},
               "age_bins": {"q": {"every_days": 0.125, "max_days": 0.25}},
               "windows": {"w": {"every_days": 0.1}},
               "cohorts": {"by": ["release_time"]},
               "items": [{"name": "c", "type": "counts", "grid": "hp", "depth_bins": "d",
                          "age_bins": "q", "window": "w",
                          "by": ["age", "depth", "cell", "cohort", "window"]}]}
    n = 12
    stats = _stats(case, tmp_path, section, n_particles=5, planned_steps=n, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=n, stats=stats)["record"].to_arrays()
    item = stats.item("c")
    snap = item.commit()
    grid, inp, ctx = stats.inputs.grids["hp"], stats.inputs, stats.ctx
    win = ctx.windows["w"]
    assert snap["count"].dims == ("age", "depth", "cell", "cohort", "window")
    assert snap["count"].data.shape == (2, 3, grid.n_cells, 3, win.keys.size)
    assert stats.plan.shapes["c"]["count"] == (snap["count"].dims, snap["count"].data.shape)
    want = np.zeros(snap["count"].data.shape, dtype=np.int64)
    outside = 0
    clock = stats.plan.clock
    for g in range(n):
        for p in range(5):
            if rec["status"][g, p] != ALIVE:
                continue
            key = (int(inp.age_bins["q"].index(sclock.age_seconds(g, 1.0, ctx.release_step[p],
                                                                  clock.dt))),
                   int(inp.depth_bins["d"].index(rec["z"][g, p])),
                   int(grid.cell_of(rec["lon"][g, p], rec["lat"][g, p])),
                   int(ctx.cohort[p]),
                   int(win.index(clock.step_end(g))))
            if min(key) < 0:
                outside += 1
            else:
                want[key] += 1
    assert outside > 0 and want.sum() > 0
    np.testing.assert_array_equal(snap["count"].data, want)
    assert int(snap["outside"].data) == outside
    co = item.coords()
    assert co["pixel"].tolist() == grid.pixel.tolist()
    assert co["depth_lo"].tolist() == [0.0, 15.0, 40.0] and co["depth_hi"].tolist() == [15.0, 40.0, 70.0]
    assert co["window"].tolist() == win.keys.tolist()
    assert co["release_step"].tolist() == [0, 3, 5]
    dims = item.coord_dims()
    assert all(dims[k] in snap["count"].dims for k in co)
    assert co["release_time"].shape == (3,) and dims["release_time"] == "cohort"


# ---------------------------------------------------------------------------
# failures
# ---------------------------------------------------------------------------

def test_failures_transitions(tmp_path):
    case, init, numerics, n_steps = _beaching_case(track_reason=False)
    section = {"grids": {"fine": {"lonlat": {"lon": [5.0, 6.0, 0.002],
                                             "lat": [4.2, 5.8, 0.002]}}},
               "items": [{"name": "f", "type": "failures", "grid": "fine", "by": ["cell"]}]}
    stats = _stats(case, tmp_path, section, n_particles=init.n_particles,
                   planned_steps=n_steps, numerics=numerics)
    rec = synth.run(case, init, numerics, n_steps=n_steps, stats=stats)["record"].to_arrays()
    t = _transitions(init.status, rec["status"])
    totals = [int(np.count_nonzero(t == k)) for k in range(3)]
    assert min(totals) > 0, totals                         # beached, left the mesh, resuspended
    snap = stats.item("f").commit()
    assert snap["count"].dims == ("cell", "transition")
    d = _dense(stats, "f")
    assert d["count"].sum(axis=0).tolist() == [
        totals[k] - int(np.count_nonzero((t == k) & (stats.inputs.grids["fine"].cell_of(
            rec["lon"], rec["lat"]) < 0))) for k in range(3)]
    grid = stats.inputs.grids["fine"]
    cells = grid.cell_of(rec["lon"], rec["lat"])              # post-hook positions
    want = np.zeros((grid.n_cells, 3), dtype=np.int64)
    ev = t >= 0
    np.add.at(want, (cells[ev & (cells >= 0)], t[ev & (cells >= 0)]), 1)
    np.testing.assert_array_equal(d["count"], want)
    assert int(d["outside"]) == int(np.count_nonzero(ev & (cells < 0)))
    assert int(d["count"].sum() + d["outside"]) == sum(totals)
    # the pre-step positions of the events fall in other cells (the test can tell them apart)
    prev_lon = np.vstack([init.lon[None, :], rec["lon"][:-1]])
    prev_lat = np.vstack([init.lat[None, :], rec["lat"][:-1]])
    assert np.any(grid.cell_of(prev_lon, prev_lat)[ev] != cells[ev])
    co = stats.item("f").coords()
    assert co["transition"].tolist() == [name for name, _, _ in TRANSITIONS]
    assert "reason" not in co


def test_failures_reason_dim_only_when_tracked(tmp_path):
    case = synth.case_2d(n_time=12, u=3.0)
    numerics = _euler()
    section = {"items": [{"name": "f", "type": "failures", "by": []}]}
    plain = _state([6.6, 4.0], [5.0, 5.0])
    for tracked in (True, False):
        init = (plain.replace(failure_reason=np.zeros(2, dtype=np.int8)) if tracked
                else plain)
        stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=8,
                       numerics=numerics)
        rec = synth.run(case, init, numerics, n_steps=8, stats=stats)["record"].to_arrays()
        assert rec["status"][-1].tolist() == [OUTSIDE, ALIVE]
        snap = stats.item("f").commit()
        co = stats.item("f").coords()
        if tracked:
            assert snap["count"].dims == ("transition", "reason")
            assert snap["count"].data.shape == (3, 5)
            assert co["reason"].tolist() == [0, 1, 2, 3, 4]
            from kelp.engine.status import declared_codes
            assert co["reason"].tolist() == list(declared_codes(max_age=False).reasons)
            # the particle that leaves the mesh: alive -> outside, OUT_OF_BOUNDS
            want = np.zeros((3, 5), dtype=np.int64)
            want[1, int(FailureReason.OUT_OF_BOUNDS)] = 1
            np.testing.assert_array_equal(snap["count"].data, want)
        else:
            assert snap["count"].dims == ("transition",)
            assert snap["count"].data.tolist() == [0, 1, 0]
            assert "reason" not in co
        assert stats.plan.shapes["f"]["count"] == (snap["count"].dims, snap["count"].data.shape)


@pytest.mark.parametrize("max_age_steps", [None, 4])
def test_failures_reason_dim_is_the_declared_set(tmp_path, max_age_steps):
    """The ``reason`` dim of a ``failures`` item is the declared reason set
    ``0 ... 4``, also in a run with a maximum age, whatever further reason
    codes the enum reserves: no run of this version sets a reserved reason, so
    the stored layout stays the one of a run without them.  Mutant: the
    coordinate built from every member of the grown enum -> shape ``(., 11)``
    -> red."""
    import dataclasses

    from kelp.core.config import TimeConfig

    case = synth.case_2d(n_time=12, u=3.0)
    case = dataclasses.replace(
        case, mode=dataclasses.replace(case.mode, track_failure_reason=True))
    numerics = _euler()
    section = {"items": [{"name": "f", "type": "failures", "by": []}]}
    init = _state([6.6, 4.0], [5.0, 5.0]).replace(failure_reason=np.zeros(2, dtype=np.int8))
    kw = {}
    if max_age_steps is not None:
        kw["time"] = TimeConfig(max_age_days=max_age_steps * 3600.0 / 86400.0)
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=8,
                   numerics=numerics, **kw)
    synth.run(case, init, numerics, n_steps=8, stats=stats, max_age_steps=max_age_steps)
    snap = stats.item("f").commit()
    co = stats.item("f").coords()
    n_transitions = 3 if max_age_steps is None else 5
    assert snap["count"].dims == ("transition", "reason")
    assert snap["count"].data.shape == (n_transitions, 5)
    assert co["reason"].tolist() == [0, 1, 2, 3, 4]
    assert len(co["transition"]) == n_transitions
    assert int(snap["count"].data.sum()) >= 1
    assert stats.plan.shapes["f"]["count"] == (snap["count"].dims, snap["count"].data.shape)


def test_coord_dims_name_every_coordinate(tmp_path, monkeypatch):
    """``coord_dims``: the cohort table columns belong to ``cohort``, every
    other coordinate to the dim the module lists for it; a coordinate it does
    not list is refused (KeyError), never labelled ``cohort``."""
    case = synth.case_2d(n_time=12)
    numerics = _euler()
    section = {"cohorts": {"by": ["release_time"]},
               "items": [{"name": "c", "type": "counts", "by": ["cohort"]},
                         {"name": "f", "type": "failures", "by": ["cohort"]}]}
    stats = _stats(case, tmp_path, section, n_particles=2, planned_steps=3, numerics=numerics)
    _drive(stats, case, _state([4.0, 5.0], [5.0, 5.0]), numerics, name="c", t_g0=0.0,
           n_steps=3)
    cohort = {"release_step": "cohort", "release_time": "cohort"}
    assert stats.item("c").coord_dims() == cohort
    assert stats.item("f").coord_dims() == dict(cohort, transition="transition")
    for name in ("c", "f"):
        item = stats.item(name)
        dims = item.coord_dims()
        assert all(dims[k] in item.commit()["count"].dims for k in item.coords())
    f = stats.item("f")
    extra = f._extra_coords()
    monkeypatch.setattr(f, "_extra_coords", lambda: dict(extra, unlisted=np.zeros(3)))
    with pytest.raises(KeyError, match="unlisted"):
        f.coord_dims()


# ---------------------------------------------------------------------------
# Thread-count independence
# ---------------------------------------------------------------------------

def test_threads_1_and_8_equal(tmp_path):
    import numba
    case, init, numerics, n_steps = _beaching_case()
    section = {"grids": {"g": {"lonlat": {"lon": [4.0, 6.0, 0.01], "lat": [4.0, 6.0, 0.01]}},
                         "hp": {"healpix": 256, "box": [4.0, 6.0, 4.0, 6.0]}},
               "labels": {"halves": {"grid": "g", "boxes": {"west": [4.0, 5.0, 4.0, 6.0],
                                                           "east": [5.0, 6.0, 4.0, 6.0]}}},
               "depth_bins": {"d": [0.0, 1.0, 10.0, 50.0, 100.0]},
               "age_bins": {"h": {"every_days": 0.0625, "max_days": 0.25}},
               "items": [{"name": "cells", "type": "counts", "grid": "hp", "by": ["cell", "depth"],
                          "depth_bins": "d", "status": "alive_and_beached"},
                         {"name": "lab", "type": "counts", "labels": "halves",
                          "by": ["label", "age"], "age_bins": "h"},
                         {"name": "fail", "type": "failures", "grid": "g", "by": ["cell"]}]}
    before = numba.get_num_threads()
    results = []
    try:
        for threads in (1, min(8, numba.config.NUMBA_NUM_THREADS)):
            numba.set_num_threads(threads)
            stats = _stats(case, tmp_path, section, n_particles=init.n_particles,
                           planned_steps=n_steps, numerics=numerics)
            synth.run(case, init, numerics, n_steps=n_steps, stats=stats)
            results.append({name: _dense(stats, name) for name in ("cells", "lab", "fail")})
    finally:
        numba.set_num_threads(before)
    one, many = results
    for name in one:
        for arr in one[name]:
            np.testing.assert_array_equal(one[name][arr], many[name][arr], f"{name}.{arr}")
    assert int(one["fail"]["count"].sum()) > 0 and int(one["cells"]["count"].sum()) > 0
    assert stats.item("lab").coords()["label_name"].tolist() == ["west", "east"]


def test_item_types_registered_by_the_collection_module():
    """A configured run imports only ``kelp.statistics.collection``; the item types must be there."""
    import subprocess
    import sys
    code = ("from kelp.statistics.collection import build_statistics_set\n"
            "from kelp.statistics.base import ITEM_TYPES\n"
            "assert {'counts', 'failures'} <= set(ITEM_TYPES), sorted(ITEM_TYPES)\n")
    src = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          env={**__import__("os").environ, "PYTHONPATH": src})
    assert proc.returncode == 0, proc.stderr
