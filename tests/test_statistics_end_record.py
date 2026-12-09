"""Tests for the per-particle end record (``statistics.end_record``).

With ``statistics.end_record: true``, the set keeps one standing outcome per
particle in ``tables/_set`` and in the ``_set`` restart group: ``end_n``
(int64, -1 while ALIVE or not released), ``end_status`` (int8: 0 none,
1 beached, 2 outside), ``end_reason`` (int8, only when failure reasons are
tracked), ``end_lon``, ``end_lat``, ``end_z`` (float64 geographic position,
NaN when none) and ``resuspensions`` (int32).
"""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
import pytest

from kelp.core.config import NumericsConfig
from kelp.core.particles import FailureReason, ParticleStatus, make_state
from kelp.statistics.merge import concat_statistics
from kelp.statistics.read import open_statistics
from kelp.statistics.store import read_generation
from kelp.writers import load_restart, write_restart_file
from tests import _stats_synth as synth
from tests import _stats_tracks as tracks
from tests.test_statistics_counts import _beaching_case

_ALIVE = int(ParticleStatus.ALIVE)
_BEACHED = int(ParticleStatus.BEACHED)
_OUTSIDE = int(ParticleStatus.OUTSIDE)
_NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

_MINIMAL_SECTION = {
    "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
    "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}],
}


def _end_section(**extra):
    sec = copy.deepcopy(_MINIMAL_SECTION)
    sec["end_record"] = True
    sec.update(extra)
    return sec


def _hand_set_3d_reasons(tmp_path, section, init, *, n_steps=10, store_path=None):
    """Build and begin a hand-driven set on the 2-D case with custom ``init``."""
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    stats = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=n_steps, numerics=numerics,
                            output_path=None if store_path is None else str(store_path))
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=3600.0, direction=1, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0)
    return stats


def _assert_tables_bitwise(got, want, cols):
    """Compare selected dataset columns bit for bit (including NaN positions)."""
    for col in cols:
        a = np.asarray(got[col].values)
        b = np.asarray(want[col].values)
        assert a.dtype == b.dtype and a.shape == b.shape, col
        np.testing.assert_array_equal(a, b, err_msg=col)


# ---------------------------------------------------------------------------
# Transition rule, clearing, activation, never-released
# ---------------------------------------------------------------------------

def test_beaching_resuspension_and_beaching_again(tmp_path):
    from kelp.statistics.records import END_STATUS, SET_STEP_RULES, SetRecords
    assert END_STATUS == ("none", "beached", "outside")
    assert SET_STEP_RULES == {"end_n": "nonneg", "release_n": "nonneg"}
    rec = SetRecords()
    assert rec.state_bytes(10, True) == 380
    assert rec.state_bytes(10, False) == 370

    # Statuses of one particle after steps 0..7: A A B B A A B B
    # (ALIVE -> BEACHED in steps 2 and 6; BEACHED -> ALIVE in step 4)
    init = make_state(np.array([4.5]), np.array([4.5]), z=np.array([1.0])).replace(
        failure_reason=np.zeros(1, dtype=np.int8))
    store = tmp_path / "end.zarr"
    stats = _hand_set_3d_reasons(tmp_path, _end_section(), init, n_steps=8, store_path=store)

    statuses = [_ALIVE, _ALIVE, _BEACHED, _BEACHED, _ALIVE, _ALIVE, _BEACHED, _BEACHED]
    lons = [4.6, 4.7, 5.1, 5.1, 5.1, 5.2, 5.4, 5.4]
    lats = [4.6, 4.7, 5.2, 5.2, 5.2, 5.3, 5.6, 5.6]
    zs = [1.0, 1.5, 3.5, 3.5, 3.5, 2.0, 4.0, 4.0]
    reasons = [0, 0, 1, 1, 0, 0, 2, 2]

    snapshots = {}
    cur = init
    for g in range(8):
        nxt = cur.replace(
            lon=np.array([lons[g]]),
            lat=np.array([lats[g]]),
            z=np.array([zs[g]]),
            status=np.array([statuses[g]], dtype=cur.status.dtype),
            failure_reason=np.array([reasons[g]], dtype=np.int8),
        )
        stats.update(cur, nxt, g)
        cur = nxt
        if g in (2, 4, 7):
            stats.commit(g)
            snapshots[g + 1] = open_statistics(str(store)).table("_set")

    # After step 2 (step end 3): beached at (5.1, 5.2, 3.5) with reason 1
    t3 = snapshots[3]
    assert (int(t3["end_n"][0]), int(t3["end_status"][0]), int(t3["end_reason"][0]),
            int(t3["resuspensions"][0])) == (3, 1, 1, 0)
    assert (float(t3["end_lon"][0]), float(t3["end_lat"][0]),
            float(t3["end_z"][0])) == (5.1, 5.2, 3.5)

    # After step 4 (step end 5): resuspended -> every column of the record cleared,
    # resuspensions incremented
    t5 = snapshots[5]
    assert int(t5["end_n"][0]) == -1
    assert int(t5["end_status"][0]) == 0
    assert int(t5["end_reason"][0]) == 0
    assert int(t5["resuspensions"][0]) == 1
    assert all(np.isnan(float(t5[c][0])) for c in ("end_lon", "end_lat", "end_z"))

    # After step 7 (step end 8): beached again in step 6 (step end 7)
    t = snapshots[8]
    assert (int(t["end_n"][0]), int(t["end_status"][0]),
            int(t["resuspensions"][0])) == (7, 1, 1)
    assert int(t["end_reason"][0]) == 2
    assert (float(t["end_lon"][0]), float(t["end_lat"][0]),
            float(t["end_z"][0])) == (5.4, 5.6, 4.0)

    res = open_statistics(str(store))
    assert res.attrs["end_status_codes"] == ["none", "beached", "outside"]


def test_outside_keeps_the_retained_position_and_the_reason(tmp_path):
    import xarray as xr

    case = synth.case_2d(n_time=8, u=1.0, v=0.0)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    # Particle 0 starts near the east boundary (7.0 E) and exits the mesh; particle 1 stays inside.
    init = make_state(np.array([6.98, 4.5]), np.array([5.0, 5.0])).replace(
        failure_reason=np.zeros(2, dtype=np.int8))
    store = tmp_path / "out_stats.zarr"
    traj = tmp_path / "out_traj.nc"
    stats = synth.stats_for(_end_section(), case, tmp_path, n_particles=2, planned_steps=6,
                            numerics=numerics, output_path=str(store))
    synth.run(case, init, numerics, n_steps=6, stats=stats, path=traj)

    with xr.open_dataset(traj) as ds:
        statuses = ds["status"].values[0]
        last_lon = float(ds["lon"].values[0, -1])
        last_lat = float(ds["lat"].values[0, -1])
        last_z = float(ds["z"].values[0, -1])
        traj_reason = int(ds["failure_reason"].values[0, -1])

    # Find step where particle 0 first became OUTSIDE (obs index k is step end k + 1)
    out_steps = np.flatnonzero(statuses == _OUTSIDE)
    assert out_steps.size > 0
    first_out = int(out_steps[0])

    t = open_statistics(str(store)).table("_set")
    assert int(t["end_status"][0]) == 2
    assert int(t["end_n"][0]) == first_out + 1
    assert int(t["end_reason"][0]) == traj_reason
    assert int(t["end_reason"][0]) == int(FailureReason.OUT_OF_BOUNDS)
    assert float(t["end_lon"][0]) == last_lon
    assert float(t["end_lat"][0]) == last_lat
    assert float(t["end_z"][0]) == last_z
    assert int(t["resuspensions"][0]) == 0

    # Particle 1 stayed alive
    assert int(t["end_status"][1]) == 0
    assert int(t["end_n"][1]) == -1
    assert int(t["end_reason"][1]) == 0
    assert all(np.isnan(float(t[c][1])) for c in ("end_lon", "end_lat", "end_z"))


def test_particle_not_alive_at_its_activation(tmp_path):
    # Hand-built state: particle 0 is OUTSIDE at release step 2; particle 1 is BEACHED at release step 2
    init = make_state(np.array([4.2, 5.3]), np.array([4.8, 5.7]), z=np.array([2.5, 6.0])).replace(
        status=np.array([_OUTSIDE, _BEACHED], dtype=np.int32),
        release_step=np.array([2, 2], dtype=np.int32),
        failure_reason=np.array([2, 1], dtype=np.int8),
    )
    store = tmp_path / "act.zarr"
    stats = _hand_set_3d_reasons(tmp_path, _end_section(), init, n_steps=4, store_path=store)

    # Before release step 2 (g = 0, 1): nothing recorded yet
    for g in (0, 1):
        stats.update(init, init, g)
    stats.commit(1)
    t_before = open_statistics(str(store)).table("_set")
    np.testing.assert_array_equal(t_before["end_n"].values, [-1, -1])
    np.testing.assert_array_equal(t_before["end_status"].values, [0, 0])

    # At step g == r == 2: recorded with end_n = 2, end_reason = 0, pre-step (seed) position
    moved = init.replace(lon=np.array([6.0, 6.1]), lat=np.array([6.2, 6.3]),
                         z=np.array([9.0, 9.5]))
    stats.update(init, moved, 2)
    stats.update(moved, moved, 3)
    stats.commit(3)

    t = open_statistics(str(store)).table("_set")
    np.testing.assert_array_equal(t["end_n"].values, [2, 2])
    np.testing.assert_array_equal(t["end_status"].values, [2, 1])
    np.testing.assert_array_equal(t["end_reason"].values, [0, 0])
    np.testing.assert_array_equal(t["end_lon"].values, [4.2, 5.3])
    np.testing.assert_array_equal(t["end_lat"].values, [4.8, 5.7])
    np.testing.assert_array_equal(t["end_z"].values, [2.5, 6.0])
    np.testing.assert_array_equal(t["resuspensions"].values, [0, 0])


def test_never_released_particle_keeps_none_values(tmp_path):
    # Particle 0 is released at step 0 and stays alive; particle 1 has release_step beyond n_steps
    init = make_state(np.array([4.5, 5.5]), np.array([4.5, 5.5]), z=np.array([1.0, 2.0])).replace(
        status=np.array([_ALIVE, _NOT_RELEASED], dtype=np.int32),
        release_step=np.array([0, 20], dtype=np.int32),
        failure_reason=np.zeros(2, dtype=np.int8),
    )
    store = tmp_path / "never.zarr"
    stats = _hand_set_3d_reasons(tmp_path, _end_section(), init, n_steps=5, store_path=store)
    track = [([4.6 + 0.05 * k, 5.5], [4.5, 5.5], [_ALIVE, _NOT_RELEASED]) for k in range(5)]
    tracks.drive(stats, init, track)
    stats.commit(4)

    t = open_statistics(str(store)).table("_set")
    assert int(t["end_n"][1]) == -1
    assert int(t["end_status"][1]) == 0
    assert int(t["end_reason"][1]) == 0
    assert int(t["resuspensions"][1]) == 0
    assert all(np.isnan(float(t[c][1])) for c in ("end_lon", "end_lat", "end_z"))


# ---------------------------------------------------------------------------
# Agreement with failures, optional key, optional end_reason
# ---------------------------------------------------------------------------

def test_end_record_agrees_with_the_failures_item(tmp_path):
    case, init, numerics, n_steps = _beaching_case(track_reason=True)
    section = {
        "end_record": True,
        "grids": {"fine": {"lonlat": {"lon": [4.0, 6.5, 0.25], "lat": [4.0, 6.5, 0.25]}}},
        "items": [{"name": "f", "type": "failures", "grid": "fine", "by": ["cell"]}],
    }
    store = tmp_path / "agree.zarr"
    stats = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=n_steps, numerics=numerics, output_path=str(store))
    rec = synth.run(case, init, numerics, n_steps=n_steps, stats=stats)["record"].to_arrays()

    res = open_statistics(str(store))
    f = res.items["f"]
    t = res.table("_set")

    a2b = int(f["count"].sel(transition="alive_to_beached").sum())
    a2o = int(f["count"].sel(transition="alive_to_outside").sum())
    b2a = int(f["count"].sel(transition="beached_to_alive").sum())
    assert int(f["outside"].sum()) == 0
    assert a2b > 0 and a2o > 0 and b2a > 0, (a2b, a2o, b2a)

    assert int(t["resuspensions"].sum()) == b2a
    assert int((t["end_status"] == 1).sum()) == a2b - b2a
    assert int((t["end_status"] == 2).sum()) == a2o

    final_status = rec["status"][-1]
    want_code = np.where(final_status == _BEACHED, 1,
                         np.where(final_status == _OUTSIDE, 2, 0)).astype(np.int8)
    np.testing.assert_array_equal(t["end_status"].values, want_code)
    assert res.attrs["end_status_codes"] == ["none", "beached", "outside"]

    # Memory estimate accounts for 38 B per particle in particle state and checkpoint copies
    sec_no = {k: v for k, v in section.items() if k != "end_record"}
    stats_no = synth.stats_for(sec_no, case, tmp_path, n_particles=init.n_particles,
                               planned_steps=n_steps, numerics=numerics)
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats_no)
    mem_yes = dict(stats.memory)
    mem_no = dict(stats_no.memory)
    assert mem_yes["particle state"] - mem_no["particle state"] == 38 * init.n_particles
    assert mem_yes["checkpoint copies"] - mem_no["checkpoint copies"] == 38 * init.n_particles


@pytest.mark.parametrize("end_record_opt", [None, False])
def test_without_the_key_the_set_table_is_unchanged(end_record_opt, tmp_path):
    case = synth.case_2d(n_time=6)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    section = copy.deepcopy(_MINIMAL_SECTION)
    if end_record_opt is not None:
        section["end_record"] = end_record_opt
    store = tmp_path / "plain.zarr"
    init = make_state(np.array([4.5, 5.0]), np.array([5.0, 5.0])).replace(
        failure_reason=np.zeros(2, dtype=np.int8))
    stats = synth.stats_for(section, case, tmp_path, n_particles=2, planned_steps=4,
                            numerics=numerics, output_path=str(store))
    synth.run(case, init, numerics, n_steps=4, stats=stats)
    payload = stats.commit(3)

    res = open_statistics(str(store))
    t = res.table("_set")
    assert sorted(t.variables) == ["last_covered_step", "particle"]
    assert "end_status_codes" not in res.attrs
    assert "_set" not in payload["arrays"]


def test_end_reason_only_when_reasons_are_tracked(tmp_path):
    for track_reason, expected_bytes in ((True, 38), (False, 37)):
        sub = tmp_path / f"tr_{track_reason}"
        sub.mkdir()
        case, init, numerics, n_steps = _beaching_case(track_reason=track_reason)
        store = sub / "s.zarr"
        stats = synth.stats_for(_end_section(), case, sub, n_particles=init.n_particles,
                                planned_steps=n_steps, numerics=numerics, output_path=str(store))
        synth.run(case, init, numerics, n_steps=n_steps, stats=stats)
        payload = stats.commit(n_steps - 1)

        t = open_statistics(str(store)).table("_set")
        if track_reason:
            assert "end_reason" in t.data_vars
            assert t["end_reason"].dtype == np.int8
            assert "end_reason" in payload["arrays"]["_set"]
        else:
            assert "end_reason" not in t.data_vars
            assert "end_reason" not in payload["arrays"]["_set"]
        assert stats._records.state_bytes(init.n_particles, track_reason) == (
            expected_bytes * init.n_particles)


# ---------------------------------------------------------------------------
# Restart, legs, shared _set group, refusal, shards
# ---------------------------------------------------------------------------

def _find_beaching_then_resuspension_cut(case, init, numerics, n_steps):
    """Find a global step ``cut`` where at least one particle is currently
    BEACHED at step ``cut - 1`` and is resuspended (BEACHED -> ALIVE) in step
    ``>= cut``."""
    rec = synth.run(case, init, numerics, n_steps=n_steps)["record"].to_arrays()
    st = rec["status"]
    for cut in range(1, n_steps - 1):
        beached_at_cut = st[cut - 1] == _BEACHED
        later = st[cut:]
        if np.any(beached_at_cut & np.any(later == _ALIVE, axis=0)):
            return cut
    raise AssertionError("synthetic case did not beach before a later resuspension")


def test_restart_round_trip_and_two_legs(tmp_path):
    case, init, numerics, n_steps = _beaching_case(track_reason=True)
    cut = _find_beaching_then_resuspension_cut(case, init, numerics, n_steps)
    section = _end_section()

    # Uncut reference
    uncut_store = tmp_path / "uncut.zarr"
    stats_u = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                              planned_steps=n_steps, numerics=numerics,
                              output_path=str(uncut_store))
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats_u)

    # Leg 1: steps 0 .. cut - 1 with standalone restart at step cut - 1
    leg1_store = tmp_path / "leg1.zarr"
    rst_path = tmp_path / "leg1_restart.nc"
    stats1 = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                             planned_steps=n_steps, numerics=numerics,
                             output_path=str(leg1_store))
    synth.run(case, init, numerics, n_steps=cut, stats=stats1,
              checkpoint_freq=cut, restart_path=str(rst_path))
    rst = load_restart(str(rst_path))
    assert rst["step_i"] == cut - 1
    assert rst["statistics"] is not None

    # Leg 2: steps cut .. n_steps - 1 resumed from the standalone restart
    leg2_store = tmp_path / "leg2.zarr"
    stats2 = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                             planned_steps=n_steps, start_step_i=cut, numerics=numerics,
                             output_path=str(leg2_store), restart=rst["statistics"])
    synth.run(case, rst["state"], numerics, n_steps=n_steps - cut, stats=stats2,
              start_step_i=cut, sim_time_start=float(cut) * numerics.dt,
              wet_streak=rst.get("wet_streak"))

    merged = concat_statistics([str(leg1_store), str(leg2_store)],
                               str(tmp_path / "merged_legs.zarr"), kind="legs")

    t_u = open_statistics(str(uncut_store)).table("_set")
    t_m = open_statistics(str(merged)).table("_set")
    cols = ("particle", "end_n", "end_status", "end_reason",
            "end_lon", "end_lat", "end_z", "resuspensions")
    _assert_tables_bitwise(t_m, t_u, cols)
    assert int(t_m["resuspensions"].sum()) > 0


def test_end_record_and_cohorts_share_the_set_restart_group(tmp_path):
    case, init, numerics, n_steps = _beaching_case(track_reason=True)
    # Give particles two release steps so cohorts have multiple rows
    rs = np.where(np.arange(init.n_particles) % 2 == 0, 0, 2).astype(np.int32)
    init = init.replace(
        release_step=rs,
        status=np.where(rs > 0, _NOT_RELEASED, _ALIVE).astype(init.status.dtype),
    )
    section = _end_section(cohorts={"by": ["release_time"]})
    cut = 6

    uncut_store = tmp_path / "uncut.zarr"
    stats_u = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                              planned_steps=n_steps, numerics=numerics,
                              output_path=str(uncut_store))
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats_u)

    leg1_store = tmp_path / "leg1.zarr"
    rst_path = tmp_path / "leg1_restart.nc"
    stats1 = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                             planned_steps=n_steps, numerics=numerics,
                             output_path=str(leg1_store))
    synth.run(case, init, numerics, n_steps=cut, stats=stats1,
              checkpoint_freq=cut, restart_path=str(rst_path))
    rst = load_restart(str(rst_path))
    set_arrays = rst["statistics"]["arrays"]["_set"]
    # Both cohort arrays AND end record arrays share the _set restart group
    assert "cohort" in set_arrays
    assert any(k.startswith("cohort_table__") for k in set_arrays)
    for col in ("end_n", "end_status", "end_reason", "end_lon", "end_lat",
                "end_z", "resuspensions"):
        assert col in set_arrays, col

    leg2_store = tmp_path / "leg2.zarr"
    stats2 = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                             planned_steps=n_steps, start_step_i=cut, numerics=numerics,
                             output_path=str(leg2_store), restart=rst["statistics"])
    synth.run(case, rst["state"], numerics, n_steps=n_steps - cut, stats=stats2,
              start_step_i=cut, sim_time_start=float(cut) * numerics.dt,
              wet_streak=rst.get("wet_streak"))

    merged = concat_statistics([str(leg1_store), str(leg2_store)],
                               str(tmp_path / "merged_legs.zarr"), kind="legs")
    t_u = open_statistics(str(uncut_store)).table("_set")
    t_m = open_statistics(str(merged)).table("_set")
    _assert_tables_bitwise(t_m, t_u, (
        "particle", "cohort", "release_step", "release_time",
        "end_n", "end_status", "end_reason", "end_lon", "end_lat", "end_z", "resuspensions",
    ))


def test_resume_without_an_end_record_array_is_refused(tmp_path):
    case, init, numerics, n_steps = _beaching_case(track_reason=True)
    section = _end_section()
    cut = 4
    leg1_store = tmp_path / "leg1.zarr"
    rst_path = tmp_path / "leg1_restart.nc"
    stats1 = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                             planned_steps=n_steps, numerics=numerics,
                             output_path=str(leg1_store))
    synth.run(case, init, numerics, n_steps=cut, stats=stats1,
              checkpoint_freq=cut, restart_path=str(rst_path))
    rst = load_restart(str(rst_path))

    # Drop '_set/end_n' from the restart payload
    broken = copy.deepcopy(rst["statistics"])
    broken["arrays"]["_set"].pop("end_n")
    leg2_store = tmp_path / "leg2.zarr"
    stats2 = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                             planned_steps=n_steps, start_step_i=cut, numerics=numerics,
                             output_path=str(leg2_store), restart=broken)
    with pytest.raises(ValueError,
                       match=r"statistics: the restart has no array '_set/end_n', "
                             r"which statistics\.end_record needs"):
        synth.run(case, rst["state"], numerics, n_steps=n_steps - cut, stats=stats2,
                  start_step_i=cut, sim_time_start=float(cut) * numerics.dt,
                  wet_streak=rst.get("wet_streak"))
    assert not leg2_store.exists()


def test_end_record_in_three_shards(tmp_path):
    case, init, numerics, n_steps = _beaching_case(track_reason=True)
    section = _end_section()
    n_total = init.n_particles

    full_store = tmp_path / "full.zarr"
    stats_full = synth.stats_for(section, case, tmp_path, n_particles=n_total,
                                 planned_steps=n_steps, numerics=numerics,
                                 output_path=str(full_store))
    synth.run(case, init, numerics, n_steps=n_steps, stats=stats_full)

    cuts = [0, 7, 15, n_total]
    shard_stores = []
    for k, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        s_store = tmp_path / f"shard_{k}.zarr"
        sub_state = init.subset(slice(lo, hi))
        stats_s = synth.stats_for(section, case, tmp_path, n_particles=hi - lo,
                                  particle_offset=lo, planned_steps=n_steps,
                                  numerics=numerics, output_path=str(s_store))
        stats_s.expected_particles = (0, n_total)
        synth.run(case, sub_state, numerics, n_steps=n_steps, stats=stats_s,
                  particle_offset=lo)
        shard_stores.append(str(s_store))

    merged = concat_statistics(shard_stores, str(tmp_path / "merged_shards.zarr"),
                               kind="shards", expected_particles=n_total)
    t_full = open_statistics(str(full_store)).table("_set")
    t_m = open_statistics(str(merged)).table("_set")
    cols = ("particle", "end_n", "end_status", "end_reason",
            "end_lon", "end_lat", "end_z", "resuspensions")
    _assert_tables_bitwise(t_m, t_full, cols)
    assert open_statistics(str(merged)).attrs["end_status_codes"] == [
        "none", "beached", "outside"]
    # Also confirm raw generation tables agree on dtypes
    raw = read_generation(str(merged))["tables"]["_set"]
    assert raw["end_n"][0].dtype == np.int64
    assert raw["end_status"][0].dtype == np.int8
    assert raw["end_reason"][0].dtype == np.int8
    assert raw["end_lon"][0].dtype == np.float64
    assert raw["end_lat"][0].dtype == np.float64
    assert raw["end_z"][0].dtype == np.float64
    assert raw["resuspensions"][0].dtype == np.int32
