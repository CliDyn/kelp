"""In-run statistics with ``time.max_age_days`` against the every-step oracle.

The scenarios of ``tests/test_statistics_oracle.py`` (delayed release,
beaching with resuspension, particles that leave the mesh, RK2, the failure
reason tracked in 2-D) run once more with a maximum particle age, a
trajectory file written at every step and a statistics section that holds
the scenario's items plus one item of every other type: ``budget``,
``failures`` without keys, ``regions``, ``age_moments``, ``along_path``,
``sums``, ``field_events`` (the two-entry field of
``tests/test_statistics_oracle_format2.py``, holds, streams), ``pair_separation``
and the end record.  A particle released at step ``r`` with a maximum age of
``N`` steps moves in the steps ``r .. r+N-1``; at the start of step
``e = r + N`` it is EXPIRED (status 5), from ALIVE or, with resuspension on,
from BEACHED.  ``tests/_stats_oracle.py`` reads status 5 from the records
(the record after step ``e`` holds the final position, later records are
NaN and the particle stays at that position) and recomputes every item with
expired as an end state of its own; the store must equal it: integers
exactly, positions bit for bit.

Preconditions: at least one particle is ALIVE -> EXPIRED and one BEACHED ->
EXPIRED, one snapshot age equals the maximum age, and the expired causes
appear in failures, snapshots, regions, field_events (status rows) and the
end record.  The closure identities of the items hold on the store.
"""
from __future__ import annotations

import copy
import dataclasses
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from kelp.core.config import TimeConfig
from kelp.core.particles import ParticleStatus
from tests import _stats_oracle as O
from tests import _stats_synth as synth
from tests import test_statistics_oracle as base
from tests.test_statistics_oracle_format2 import _write_two_entry_field
from tests.test_statistics_tables_oracle import _store_view, assert_store_equals_oracle

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
EXPIRED = int(ParticleStatus.EXPIRED)

#: Maximum age in steps per scenario ``(three_d, direction)``, chosen so that
#: a strip particle is BEACHED at the start of its retirement step and the
#: leavers leave the mesh before it: 8 steps of 1 h forward in 2-D (the strip
#: is dry at the end of steps 5 .. 8), 12 steps backward in 2-D (dry at the
#: end of steps 9 .. 12), 12 steps of 30 min in 3-D.
MAX_AGE_STEPS = {(False, 1): 8, (False, -1): 12, (True, 1): 12}
#: Clusters of the sixth seed column (0: unpaired), per dimensionality; the
#: members of a cluster share their release step and cohort.
PAIRS = {
    # 2-D: crossers (0, 3) and (1, 4), strip particles (6, 8), the east and
    # west leavers (9, 11) and (10, 12)
    False: {1: (0, 3), 2: (1, 4), 3: (6, 8), 4: (9, 11), 5: (10, 12)},
    # 3-D: crossers (0, 3), strip particles (5, 7), leavers (9, 11), (10, 12)
    True: {1: (0, 3), 2: (5, 7), 3: (9, 11), 4: (10, 12)},
}


def _pair_ids(three_d: bool, n_part: int) -> np.ndarray:
    ids = np.zeros(n_part, dtype=np.int64)
    for cid, members in PAIRS[three_d].items():
        ids[list(members)] = cid
    return ids


def _ages_days(sc, n_max: int) -> List[float]:
    """The snapshot ages of the scenario plus the maximum age, in days."""
    return sorted(set(base.AGES) | {n_max * sc.dt / 86400.0})


def _section(sc, tmp: Path, n_max: int) -> dict:
    """The scenario's section plus one item of every other type, and
    positions at the maximum age and one and three steps after it (the
    record after the retirement step holds the position; later records are
    NaN and the particle keeps it)."""
    sec = copy.deepcopy(sc.section)
    x0, x1 = (4.0, 6.0) if sc.three_d else (3.0, 7.0)
    hold_days = 0.0625 if sc.three_d else 0.125
    field_path, _l, _a, _d = _write_two_entry_field(tmp / "field.nc", x0 - 0.1, x1 + 0.1,
                                                    step=0.05, with_gap=True)
    sec["end_record"] = True
    sec["beyond_max"] = "count"
    sec["pairs"] = {"max_cluster": 2}
    sec["quantities"] = {"separation": {"quantum": 50.0, "max": 1.0e6}}
    sec["grids"]["fgrid"] = {"lonlat": {"lon": [x0 - 0.1, x1 + 0.1, 0.05],
                                        "lat": [x0 - 0.1, x1 + 0.1, 0.05]}}
    sec["fields"] = {"f2": {"grid": "fgrid", "file": field_path, "var": "val"}}
    ages = _ages_days(sc, n_max)
    sec["items"] += [
        {"name": "at_max", "type": "snapshots", "grid": "lab", "by": ["cell", "cohort"],
         "ages_days": [n * sc.dt / 86400.0 for n in (n_max, n_max + 1, n_max + 3)],
         "per_particle": True},
        {"name": "bud", "type": "budget", "window": "d", "by": ["window", "cohort"]},
        {"name": "fates", "type": "failures", "by": []},
        {"name": "reg", "type": "regions", "labels": "layered", "by": ["cohort"],
         "duration_bins": "a", "per_particle": True, "log": True},
        {"name": "mom", "type": "age_moments", "ages_days": ages, "by": ["cohort"],
         "displacement": True},
        {"name": "path", "type": "along_path", "path_length": True,
         "exposure": {"labels": "layered", "layer": 0, "decay_per_day": [0.0, 0.5]}},
        {"name": "sm", "type": "sums", "grid": "lab", "by": ["cell"], "quantities": ["u", "v"]},
        {"name": "fe", "type": "field_events", "field": "f2", "levels": [-0.1, 0.0, 0.1],
         "holds": [{"offset": 0.05, "days": hold_days, "hold": "side", "candidate": "first",
                    "log": True},
                   {"offset": 0.05, "days": 2 * hold_days, "hold": "offset",
                    "candidate": "any", "log": True},
                   {"offset": 0.0, "days": 0.0, "hold": "side", "candidate": "first",
                    "log": False}],
         "by": ["hold", "field", "level", "cohort"], "log": True, "pending_capacity": 16.0,
         "stream": True},
        {"name": "pairs", "type": "pair_separation", "by": ["cohort"], "ages_days": ages,
         "moments": True, "scales_km": [1.0, 3.0, 10.0], "log": True},
    ]
    return sec


def _run(sc, tmp: Path, n_max: int) -> dict:
    """The scenario run with ``max_age_steps = n_max``, its store, records and oracle."""
    from kelp.tracking import run_single_realization
    from kelp.writers import TrajectoryWriter, load_trajectories

    section = _section(sc, tmp, n_max)
    traj, store = tmp / "run.nc", tmp / "run_stats.zarr"
    case, numerics, direction = sc.case, sc.numerics, sc.direction
    mode = dataclasses.replace(case.mode, time_dir=float(direction))
    n_time = int(case.ds.sizes["time"])
    start_time_idx = 0 if direction > 0 else n_time - 1
    pair_ids = _pair_ids(sc.three_d, sc.init.n_particles)
    dump: List[dict] = []
    days = n_max * sc.dt / 86400.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        stats = synth.stats_for(section, case, tmp, n_particles=sc.init.n_particles,
                                planned_steps=sc.n_steps, numerics=numerics,
                                output_path=str(store), sample_dump=dump,
                                particle_pairs=pair_ids, time=TimeConfig(max_age_days=days))
    stats.preflight(state=sc.init, mesh=case.mesh, mode=mode, numerics=numerics, ds=case.ds,
                    sim_time_start=None, start_time_idx=start_time_idx,
                    file_times=case.file_times, n_time_total=n_time, on_exhausted="stop",
                    temporal_interp=True, dt=sc.dt, direction=direction, start_step_i=0,
                    n_steps=sc.n_steps, particle_offset=0, realization_id=0)
    writer = TrajectoryWriter(str(traj), sc.init.n_particles)
    writer.open()
    try:
        run_single_realization(
            case.mesh, case.ds, case.reader, sc.init, mode, numerics, writer=writer,
            start_time_idx=start_time_idx, n_steps=sc.n_steps, n_time_total=n_time,
            verbose=False, checkpoint_freq=0, temporal_interp=True,
            file_times=case.file_times, file_dt=case.file_dt, sim_time_start=None,
            start_step_i=0, particle_offset=0, realization_id=0, stats=stats,
            sample_vars=list(stats.read_vars()) or None, max_age_steps=n_max)
    finally:
        writer.close()
    view = _store_view(store)
    attrs = view["gen"]["root_attrs"]
    traj_data = load_trajectories(str(traj))
    steps = O.steps_from_records(traj_data, t_g0=float.fromhex(attrs["t_g0_hex"]),
                                 dt=float(attrs["dt"]), direction=int(attrs["direction"]))
    store_values = {it["name"]: view["gen"]["coords"][it["name"]]["value"][0]
                    for it in section["items"] if it["type"] == "field_events"}
    orc = O.oracle(section, steps, clock_attrs=attrs, planned_steps=sc.n_steps,
                   particle_offset=0, three_d=sc.three_d, reason=steps.get("reason1"),
                   samples=dump, store_values=store_values, pair_ids=pair_ids,
                   n_pulses=1, expiry=True)
    return dict(section=section, view=view, steps=steps, oracle=orc, traj=traj_data,
                pair_ids=pair_ids)


def _reached(steps: dict, n_age: int) -> int:
    """Particles whose step end of age ``n_age`` lies inside the run."""
    n_steps = steps["status1"].shape[0]
    r = np.maximum(steps["release_step"], 0)
    return int(np.sum(r + n_age - 1 <= n_steps - 1))


def _coord(gen, item, name):
    return [str(x) for x in gen["coords"][item][name][0]]


SCENARIOS = [pytest.param(False, 1, id="2d-forward"), pytest.param(False, -1, id="2d-backward"),
             pytest.param(True, 1, id="3d-forward")]


@pytest.mark.parametrize("three_d,direction", SCENARIOS)
def test_statistics_expiry_oracle(three_d, direction, tmp_path):
    """Every item of the store equals the oracle with expiry.

    Red on an oracle without the expired rules (the ``failures``,
    ``snapshots``, ``regions``, ``field_events``, ``pair_separation`` and
    ``age_moments`` shapes keep their old sizes, the end record keeps the
    last stranding), on the mutant of the oracle's position rule
    (``steps_from_records`` without the carried position: the expired
    particle's per-particle snapshot position is NaN where the store holds
    the frozen one), and on a source whose expiry or end rules differ."""
    sc = base._build(tmp_path, three_d, direction)
    n_max = MAX_AGE_STEPS[(three_d, direction)]
    res = _run(sc, tmp_path, n_max)
    steps, gen = res["steps"], res["view"]["gen"]
    s0, s1 = steps["status0"], steps["status1"]
    rel = np.maximum(steps["release_step"], 0)
    n_steps = s1.shape[0]

    # -- preconditions: both kinds of expiry, at the retirement step
    a2e = (s0 == ALIVE) & (s1 == EXPIRED)
    b2e = (s0 == BEACHED) & (s1 == EXPIRED)
    assert a2e.sum() > 0 and b2e.sum() > 0, (int(a2e.sum()), int(b2e.sum()))
    g_exp, p_exp = np.nonzero(a2e | b2e)
    assert (g_exp == rel[p_exp] + n_max).all()
    for g, p in zip(g_exp, p_exp):                           # no motion in the expiry step
        assert not steps["moved"][g, p]
        assert np.all(s1[g:, p] == EXPIRED)
    # a particle that does not expire by the end of the run is the one released late
    for p in range(s1.shape[1]):
        if rel[p] + n_max < n_steps and s1[rel[p] + n_max - 1, p] in (ALIVE, BEACHED):
            assert s1[-1, p] == EXPIRED, p
    # a snapshot age equals the maximum age (counted at the position) and one lies beyond it
    n_ages = [int(round(a * 86400.0 / sc.dt)) for a in base.AGES]
    m_ages = [int(round(a * 86400.0 / sc.dt)) for a in _ages_days(sc, n_max)]
    assert n_max in m_ages and max(n_ages) > n_max
    at_max = gen["dense"]["at_max"]
    assert int(at_max["count"][0][..., 0].sum()) + int(at_max["outside"][0][0].sum()) > 0
    assert int(at_max["ended"][0][1, :, 2].sum()) > 0         # one step later: ended, expired
    pos_state = gen["tables"]["at_max"]["state"][0]
    assert (pos_state[:, 1] == 4).any() and (pos_state[:, 2] == 4).any()
    late = pos_state[:, 2] == 4
    assert np.all(np.isfinite(gen["tables"]["at_max"]["lon"][0][late, 2]))

    # -- the store equals the oracle
    assert_store_equals_oracle(res["view"], res["oracle"])

    # -- the expired causes are there
    trans = _coord(gen, "fates", "transition")
    fates, f_dims = gen["dense"]["fates"]["count"]
    fates = np.moveaxis(fates, list(f_dims).index("transition"), -1)
    t = dict(zip(trans, fates.reshape(-1, len(trans)).sum(axis=0).tolist()))
    assert t["alive_to_expired"] == int(a2e.sum()) and t["beached_to_expired"] == int(b2e.sum())
    assert _coord(gen, "plain", "end_state") == ["beached", "outside", "expired"]
    k_beyond = n_ages.index(max(n_ages))
    assert int(gen["dense"]["plain"]["ended"][0][k_beyond, 2]) > 0
    assert int(gen["dense"]["reg"]["exits"][0][:, 3].sum()) > 0
    srows = res["view"]["rows"]["fe__status"]
    assert int(np.sum(srows["kind"] == O.STATUS_EXPIRED)) > 0
    assert int(gen["dense"]["fe"]["unresolved"][0][..., O.CAUSE_EXPIRED].sum()) > 0
    assert int(np.sum(res["view"]["rows"]["fe__holds"]["kind"] == O.HOLD_KIND_EXPIRED)) > 0
    assert int(gen["dense"]["mom"]["ended"][0][:, 2].sum()) > 0
    assert int(gen["dense"]["bud"]["count"][0][..., 4].sum()) > 0
    assert int(np.sum(gen["tables"]["_set"]["end_status"][0] == 3)) == int((s1[-1] == EXPIRED).sum())
    assert _coord(gen, "pairs", "cause") == ["beached", "outside", "expired"]
    assert int(gen["dense"]["pairs"]["closed"][0][:, 2].sum()) > 0       # (pair_age, cause, cohort)

    # -- closure identities
    final = s1[-1]
    # failures: each final end state from its transitions
    assert t["alive_to_expired"] + t["beached_to_expired"] == int((final == EXPIRED).sum())
    assert (t["alive_to_beached"] - t["beached_to_alive"] - t["beached_to_expired"]
            == int((final == BEACHED).sum()))
    assert t["alive_to_outside"] == int((final == OUTSIDE).sum())
    # snapshots (map without labels): the row sum per age is the particles that reach it
    plain = gen["dense"]["plain"]
    for k, n in enumerate(n_ages):
        row = (int(plain["count"][0][..., k].sum()) + int(plain["outside"][0][k])
               + int(plain["ended"][0][k].sum()))
        assert row == _reached(steps, n), (k, n)
    # age_moments: n + invalid + beyond + ended + no_cohort per age
    mom = gen["dense"]["mom"]
    for k, n in enumerate(m_ages):
        row = sum(int(mom[c][0][k].sum()) for c in ("n_disp", "invalid_disp", "beyond_disp",
                                                    "ended"))
        row += int(mom["no_cohort"][0][k]) if "no_cohort" in mom else 0
        assert row == _reached(steps, n), (k, n)
    # regions: every entry is an exit (four causes) or an open stay at the end
    reg = gen["dense"]["reg"]
    n_entries = int(reg["entries"][0].sum()) + int(reg["entries_outside"][0].sum())
    n_exits = int(reg["exits"][0].sum()) + int(reg["exits_outside"][0].sum())
    n_open = int((gen["tables"]["reg"]["open_region"][0] >= 0).sum())
    assert n_entries == n_exits + n_open
    # pair_separation: each started pair at an age is closed (three causes) or measured
    pairs = gen["dense"]["pairs"]
    n_pairs = len(PAIRS[three_d])
    pr = {cid: int(rel[m[0]]) for cid, m in PAIRS[three_d].items()}
    for k, n in enumerate(m_ages):
        row = sum(int(pairs[c][0][k].sum()) for c in ("n", "beyond", "invalid", "closed"))
        row += int(pairs["no_cohort"][0][k]) if "no_cohort" in pairs else 0
        assert row == sum(1 for r in pr.values() if r + n - 1 <= n_steps - 1), (k, n)
    assert n_pairs == len(pr)


def test_oracle_carries_the_position_of_an_expired_particle():
    """``steps_from_records``: the NaN records of an expired particle (after
    its first record at status 5) are the last finite position, and the
    particle does not move there; a NaN record of another status stays NaN.

    Red on the oracle without the carried position (``lon1`` NaN, ``moved``
    True: NaN differs from itself)."""
    nan = np.nan
    traj = {
        "time": np.array([3600.0, 7200.0, 10800.0, 14400.0]),
        "lon": np.array([[4.0, 4.1, 4.1, nan], [nan, 5.0, 5.1, 5.2]]),
        "lat": np.array([[5.0, 5.0, 5.0, nan], [nan, 5.0, 5.0, 5.0]]),
        "z": np.array([[0.0, 0.0, 0.0, nan], [nan, 0.0, 0.0, 0.0]]),
        "status": np.array([[ALIVE, ALIVE, EXPIRED, EXPIRED],
                            [int(ParticleStatus.NOT_RELEASED), ALIVE, ALIVE, ALIVE]]),
        "release_time": np.array([0.0, 3600.0]),
        "release_lon": np.array([3.9, 4.9]), "release_lat": np.array([5.0, 5.0]),
        "release_z": np.array([0.0, 0.0]),
    }
    st = O.steps_from_records(traj, t_g0=0.0, dt=3600.0, direction=1)
    assert st["lon1"][:, 0].tolist() == [4.0, 4.1, 4.1, 4.1]
    assert st["lon0"][3, 0] == 4.1 and not st["moved"][3, 0] and not st["moved"][2, 0]
    assert st["status1"][3, 0] == EXPIRED
    assert st["lon1"][0, 1] == 4.9 and st["lon1"][3, 1] == 5.2   # not released / alive: as before


@pytest.mark.parametrize("kind", ["end_record", "regions", "pair_separation"])
def test_oracle_refuses_expired_status_without_expiry(kind, tmp_path):
    """Status 5 in a run with ``expiry=False`` raises ``AssertionError`` in
    ``end_record``, ``regions`` and ``pair_separation`` instead of being
    silently recorded or mapped to another cause."""
    import xarray as xr

    traj = {
        "time": np.array([3600.0, 7200.0, 10800.0]),
        "lon": np.array([[4.0, 4.1, 4.1], [4.2, 4.3, 4.3]]),
        "lat": np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 5.0]]),
        "z": np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        "status": np.array([[ALIVE, ALIVE, EXPIRED], [ALIVE, ALIVE, EXPIRED]]),
        "release_time": np.array([0.0, 0.0]),
        "release_lon": np.array([3.9, 4.1]),
        "release_lat": np.array([5.0, 5.0]),
        "release_z": np.array([0.0, 0.0]),
    }
    steps = O.steps_from_records(traj, t_g0=0.0, dt=3600.0, direction=1)
    clock_attrs = {"t_g0_hex": (0.0).hex(), "dt": 3600.0, "direction": 1, "on_axis": False}
    extra = {}
    if kind == "end_record":
        sec = {
            "end_record": True,
            "grids": {"g": {"lonlat": {"lon": [3, 7, 1.0], "lat": [3, 7, 1.0]}}},
            "items": [{"name": "c", "type": "counts", "grid": "g", "by": ["cell"]}],
        }
    elif kind == "regions":
        lab_p = tmp_path / "lab.nc"
        xr.Dataset(
            {"label": (("layer", "lat", "lon"), np.zeros((1, 4, 4), dtype=np.int32))},
            coords={"lon": [3.5, 4.5, 5.5, 6.5], "lat": [3.5, 4.5, 5.5, 6.5]},
        ).to_netcdf(lab_p)
        sec = {
            "grids": {"g": {"lonlat": {"lon": [3, 7, 1.0], "lat": [3, 7, 1.0]}}},
            "labels": {"l": {"grid": "g", "file": str(lab_p), "var": "label"}},
            "items": [{"name": "r", "type": "regions", "labels": "l", "by": []}],
        }
    else:
        sec = {
            "pairs": {"max_cluster": 2},
            "quantities": {"separation": {"quantum": 50.0, "max": 1.0e6}},
            "items": [{"name": "p", "type": "pair_separation", "by": [],
                       "ages_days": [3.0 / 24.0]}],
        }
        extra["pair_ids"] = np.array([1, 1], dtype=np.int64)
    with pytest.raises(AssertionError, match="without expiry"):
        O.oracle(sec, steps, clock_attrs=clock_attrs, planned_steps=3,
                 particle_offset=0, three_d=False, reason=None, expiry=False, **extra)
