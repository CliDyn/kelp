"""In-run statistics: the ``snapshots`` item (where the particles are at given ages).

Each particle is counted once per age ``k``, at the end of the global step
``g`` with ``g - r + 1 = n_k`` (``r = max(release_step, 0)``), by its
post-hook status and position: a particle without a cohort goes to
``no_cohort``, a counted status (ALIVE, and BEACHED with ``status:
alive_and_beached``) to ``count`` at its position (or ``outside`` when a key
is -1), BEACHED and OUTSIDE otherwise to ``ended``.  The tests drive a set by
hand (``begin`` and ``update`` with a resting state whose statuses each test
sets), so every expected number follows from the rule above alone.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import NumericsConfig
from kelp.core.particles import ParticleStatus, make_state
from tests import _stats_synth as synth

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)

#: ``g``: 0.5-degree cells over the whole mesh; ``gw``: its western part (to 5.5 E).
GRIDS = {"g": {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}},
         "gw": {"lonlat": {"lon": [3, 5.5, 0.5], "lat": [3, 7, 0.5]}}}
#: Two source boxes: ``south`` (3-5 N) and ``north`` (5-6 N); north of 6 N no label.
SRC = {"src": {"grid": "g", "boxes": {"south": [3, 7, 3, 5], "north": [3, 7, 5, 6]}}}
DT = 3600.0


def _snap(name, by, ages, **kw):
    """A ``snapshots`` item."""
    return dict({"name": name, "type": "snapshots", "by": list(by), "ages_days": list(ages)},
                **kw)


def _numerics():
    return NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)


def _set(tmp_path, section, lon, lat, release, *, n_steps=10, direction=1, **kw):
    """A set begun by hand on the 2-D case with ``dt = 3600``; the state stands
    at ``(lon, lat)`` with the given release steps (``NOT_RELEASED`` where the
    release step is > 0).  ``**kw`` goes to ``build_statistics_set``.
    Returns ``(stats, init)``."""
    case = synth.case_2d(n_time=4)
    rs = np.asarray(release, dtype=np.int32)
    init = make_state(np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64))
    init = init.replace(release_step=rs,
                        status=np.where(rs > 0, NOT_RELEASED, ALIVE).astype(init.status.dtype))
    numerics = _numerics()
    stats = synth.stats_for(section, case, tmp_path, n_particles=init.n_particles,
                            planned_steps=n_steps, numerics=numerics, **kw)
    stats.begin(mesh=case.mesh, state=init, mode=case.mode, numerics=numerics, t_g0=0.0,
                on_axis=True, epoch=None, dt=DT, direction=direction, start_step_i=0,
                n_steps=n_steps, particle_offset=0, realization_id=0)
    return stats, init


def _step(stats, init, g, status):
    """``update`` of step ``g`` with the resting state at the given statuses."""
    st = init.replace(status=np.asarray(status).astype(init.status.dtype))
    stats.update(st, st, g)


def _dense(stats, name):
    """``{array name: (data, dims)}`` of an item's snapshot."""
    return {k: (v.data, v.dims) for k, v in stats.item(name).commit().items()}


@pytest.mark.parametrize("direction", [1, -1])
def test_counted_at_the_step_whose_end_has_the_age(tmp_path, direction):
    section = {"grids": GRIDS, "items": [_snap("s", ["cell"], [0.125], grid="g")]}
    stats, init = _set(tmp_path, section, [4.1] * 3, [4.1] * 3, [0, 2, 5],
                       direction=direction)
    total = [0]
    for g in range(10):
        _step(stats, init, g, [ALIVE] * 3)
        d = _dense(stats, "s")
        total.append(int(d["count"][0].sum()))
    # ages_days 0.125 = 3 steps: counted at the end of step g = r + 2, once
    assert np.diff(total).tolist() == [0, 0, 1, 0, 1, 0, 0, 1, 0, 0]
    assert stats.item("s").state_out() == {} and stats.item("s").state_bytes(3) == 0


def test_where_a_particle_is_counted(tmp_path):
    section = {"grids": GRIDS, "labels": SRC,
               "cohorts": {"by": ["release_label"], "release_label": {"labels": "src"}},
               "items": [_snap("a", ["cell", "cohort"], [0.125, 0.25], grid="gw"),
                         _snap("b", ["cell", "cohort"], [0.125, 0.25], grid="gw",
                               status="alive_and_beached")]}
    #      p0 in gw   p1 east of gw   p2 beached   p3 lost   p4, p5 released north of the labels
    lon = [4.1, 6.1, 4.1, 4.6, 4.1, 4.1]
    lat = [4.1, 4.1, 5.5, 5.5, 6.5, 6.6]
    stats, init = _set(tmp_path, section, lon, lat, [0] * 6)
    first = [ALIVE, ALIVE, BEACHED, OUTSIDE, BEACHED, ALIVE]       # steps 0-2
    later = [ALIVE, ALIVE, ALIVE, OUTSIDE, BEACHED, ALIVE]         # steps 3-5: p2 resuspended
    for g in range(6):
        _step(stats, init, g, first if g < 3 else later)
    a, b = _dense(stats, "a"), _dense(stats, "b")
    assert a["count"][1] == ("cell", "cohort", "snapshot_age")
    assert a["outside"][1] == ("snapshot_age", "cohort")
    assert a["ended"][1] == ("snapshot_age", "cohort", "end_state")
    assert a["no_cohort"][1] == ("snapshot_age",)
    for arr, _dims in a.values():
        assert arr.dtype == np.int64
    coords = stats.item("a").coords()
    assert coords["ages_days"].tolist() == [0.125, 0.25]
    assert coords["ages_days"].dtype == np.float64
    assert coords["end_state"].tolist() == ["beached", "outside"]
    assert coords["release_label"].tolist() == [0, 1]              # cohort 0 south, 1 north
    cd = stats.item("a").coord_dims()
    assert (cd["ages_days"], cd["end_state"]) == ("snapshot_age", "end_state")
    # status alive, indexed [age, cohort]
    assert a["count"][0].sum(axis=0).T.tolist() == [[1, 0], [1, 1]]          # p0; then p0 and p2
    assert a["outside"][0].tolist() == [[1, 0], [1, 0]]                      # p1
    assert a["ended"][0].tolist() == [[[0, 0], [1, 1]], [[0, 0], [0, 1]]]    # p2 beached at age 0 only
    assert a["no_cohort"][0].tolist() == [2, 2]                              # p4 (beached) and p5
    rows = a["count"][0].sum(axis=0).T + a["outside"][0] + a["ended"][0].sum(axis=2)
    assert rows.tolist() == [[2, 2], [2, 2]]                                 # the row sum
    assert (rows.sum(axis=1) + a["no_cohort"][0]).tolist() == [6, 6]         # every particle
    # alive_and_beached: the beached particle counts at its position, never in ended
    assert b["count"][0].sum(axis=0).T.tolist() == [[1, 1], [1, 1]]
    assert b["ended"][0][:, :, 0].tolist() == [[0, 0], [0, 0]]
    assert b["ended"][0][:, :, 1].tolist() == [[0, 1], [0, 1]]
    attrs = stats.item("a").attrs()
    assert attrs["measure"] == "particles at age" and attrs["status"] == "alive"
    assert attrs["snapshot_steps"] == [3, 6]
    assert stats.item("b").attrs()["status"] == "alive_and_beached"


def test_particles_released_too_late_are_not_counted(tmp_path):
    section = {"grids": GRIDS, "items": [_snap("s", ["cell"], [0.125, 0.25], grid="g")]}
    release = np.array([0, 6])
    stats, init = _set(tmp_path, section, [4.1, 4.1], [4.1, 4.1], release, n_steps=8)
    for g in range(8):
        _step(stats, init, g, np.where(release <= g, ALIVE, NOT_RELEASED))
    d = _dense(stats, "s")
    assert d["count"][0].sum(axis=0).tolist() == [1, 1]      # step 6 + 3 - 1 = 8 is after the last step
    assert d["outside"][0].tolist() == [0, 0] and d["ended"][0].tolist() == [[0, 0], [0, 0]]
    assert "no_cohort" not in d
    assert d["outside"][1] == ("snapshot_age",) and d["ended"][1] == ("snapshot_age", "end_state")


def test_window_of_the_step_end(tmp_path):
    section = {"windows": {"w": {"every_days": 0.25}},
               "items": [_snap("s", ["window"], [0.25], window="w")]}
    stats, init = _set(tmp_path, section, [4.1], [4.1], [0])
    for g in range(10):
        _step(stats, init, g, [ALIVE])
    d = _dense(stats, "s")
    assert d["count"][1] == ("window", "snapshot_age")
    assert d["count"][0][:, 0].tolist() == [0, 1]            # g = 5 ends at the start of the second window


def test_accumulators(tmp_path):
    section = {"grids": GRIDS, "labels": SRC,
               "cohorts": {"by": ["release_label"], "release_label": {"labels": "src"}},
               "items": [_snap("s", ["label", "cohort"], [0.125], labels="src")]}
    stats, _init = _set(tmp_path, section, [4.1, 4.1], [4.1, 5.5], [0, 0])
    acc = {a.name: (a.multiplicity, a.max_term) for a in stats.item("s").accumulators()}
    assert acc == {"count": (1, 1), "outside": (1, 1), "ended": (1, 1), "no_cohort": (1, 1)}
    d = _dense(stats, "s")
    assert d["count"][1] == ("layer", "label", "cohort", "snapshot_age")
    assert d["outside"][1] == ("snapshot_age", "cohort", "layer")


def test_ages_off_the_step_grid_refused_before_any_output(tmp_path):
    store = tmp_path / "s.zarr"
    section = {"grids": GRIDS, "items": [_snap("s", ["cell"], [0.3], grid="g")]}
    with pytest.raises(ValueError, match=r"ages_days\[0\].*7\.2 steps.*0\.2916666666666667, "
                                         r"0\.3333333333333333"):
        _set(tmp_path, section, [4.1], [4.1], [0], output_path=str(store))
    assert not store.exists()


def test_depth_refused_in_2d(tmp_path):
    section = {"grids": GRIDS, "depth_bins": {"z": [0.0, 50.0]},
               "items": [_snap("s", ["cell", "depth"], [0.125], grid="g", depth_bins="z")]}
    with pytest.raises(ValueError, match="depth needs a 3-D run"):
        _set(tmp_path, section, [4.1], [4.1], [0])


def test_valid_item_types_of_the_refusals_name_snapshots(tmp_path):
    """The two refusals that list the item types a run accepts name snapshots,
    and a snapshots item runs beside a periodic window."""
    import dataclasses
    hor = {"items": [{"name": "h", "type": "horizon_crossings", "by": ["direction"],
                      "depth": 10.0}]}
    with pytest.raises(ValueError, match="valid: counts, failures, crossings, snapshots"):
        _set(tmp_path, hor, [4.1], [4.1], [0])
    case = synth.case_2d(n_time=4)
    periodic = dataclasses.replace(_numerics(), periodic_lon=(3.5, 6.5))
    cross = {"items": [{"name": "x", "type": "crossings", "by": ["line"],
                        "lines": {"inline": [{"name": "l", "coords": [[4, 4], [4, 6]]}]}}]}
    with pytest.raises(ValueError, match="valid: no periodic window, or counts, failures and "
                                         "snapshots items only"):
        synth.stats_for(cross, case, tmp_path, n_particles=1, planned_steps=4,
                        numerics=periodic)
    snap = {"grids": GRIDS, "items": [_snap("s", ["cell"], [0.125], grid="g")]}
    stats = synth.stats_for(snap, case, tmp_path, n_particles=1, planned_steps=4,
                            numerics=periodic)
    assert stats.item("s").type == "snapshots"
