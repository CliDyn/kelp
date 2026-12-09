"""In-run statistics with ``time.max_age_days``: the ``budget`` item, the
secondary rules of the core items, and merges of stores with the expired status.

A particle released at step ``r`` with a maximum age of ``N`` steps moves in
the steps ``r ... r + N - 1``; it becomes EXPIRED (status 5) at the start of
step ``e = r + N`` and keeps that status.  With the key the ``budget`` item has
a fifth status ``expired`` on its ``status`` axis, so for every window the sum
over the statuses (and ``no_cohort``) is still ``P`` times the sampled step
ends of the window; without the key the axis keeps its four entries.

The sets are driven by hand (``hand_set`` / ``hand_step`` of
``tests/_stats_synth.py`` and ``drive`` of ``tests/_stats_tracks.py``) with
statuses that follow the rule, so every expected number follows from the item
rules alone.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.config import (AppConfig, DataConfig, MeshConfig, NumericsConfig,
                              TimeConfig)
from kelp.core.particles import ParticleStatus
from kelp.statistics.read import open_statistics
from tests import _stats_synth as synth
from tests import _stats_tracks as tracks

ALIVE = int(ParticleStatus.ALIVE)
BEACHED = int(ParticleStatus.BEACHED)
OUTSIDE = int(ParticleStatus.OUTSIDE)
NOT_RELEASED = int(ParticleStatus.NOT_RELEASED)
EXPIRED = int(ParticleStatus.EXPIRED)

DT = 3600.0
STATUSES = ["not_released", "alive", "beached", "outside"]
STATUSES_EXPIRY = STATUSES + ["expired"]


def _dense(stats, name):
    return {k: (v.data, v.dims) for k, v in stats.item(name).commit().items()}


def _budget(**item):
    return dict({"name": "b", "type": "budget", "by": ["window"], "window": "w"}, **item)


# ---------------------------------------------------------------------------
# budget
# ---------------------------------------------------------------------------

def test_budget_expired_status_closes_the_window(tmp_path):
    """3 particles released at 0, ``N = 2``, 3 steps in one daily window:
    p0 ALIVE, ALIVE, EXPIRED; p1 ALIVE, BEACHED, EXPIRED; p2 ALIVE, OUTSIDE,
    OUTSIDE.  ``count`` is ``[0, 4, 1, 2, 2]`` over the five statuses, the row
    sum is 3 x 3 = 9 and ``outside`` (step ends outside the window table)
    stays 0.

    Red on the source with four statuses: the axis has no "expired" and the
    two expired particles land in ``outside`` (``count`` ``[0, 4, 1, 2]``,
    ``outside`` 2)."""
    section = {"windows": {"w": {"every_days": 1.0}}, "items": [_budget()]}
    store = tmp_path / "b.zarr"
    stats, init = synth.hand_set(tmp_path, section, [4.1, 4.2, 4.3], [4.1, 4.2, 4.3],
                                 [0, 0, 0], max_age_steps=2, output_path=str(store))
    lon, lat = [4.1, 4.2, 4.3], [4.1, 4.2, 4.3]
    tracks.drive(stats, init, [
        (lon, lat, [ALIVE, ALIVE, ALIVE]),
        (lon, lat, [ALIVE, BEACHED, OUTSIDE]),
        (lon, lat, [EXPIRED, EXPIRED, OUTSIDE]),
    ])
    item = stats.item("b")
    assert item.expiry is True
    d = _dense(stats, "b")
    assert d["count"][1] == ("window", "status")
    assert d["count"][0].tolist() == [[0, 4, 1, 2, 2]]
    assert int(d["outside"][0]) == 0
    assert item.coords()["status"].tolist() == STATUSES_EXPIRY
    stats.commit(2)
    ds = open_statistics(str(store)).items["b"]
    assert ds.coords["status"].values.tolist() == STATUSES_EXPIRY
    assert int(ds["count"].sel(status="expired").sum()) == 2
    np.testing.assert_array_equal(ds["count"].sum("status").values,
                                  3 * ds["steps_in_window"].values)
    assert int(ds["outside"]) == 0


def test_budget_without_the_key_keeps_four_statuses(tmp_path):
    section = {"windows": {"w": {"every_days": 1.0}}, "items": [_budget()]}
    stats, init = synth.hand_set(tmp_path, section, [4.1, 4.2], [4.1, 4.2], [0, 0])
    tracks.drive(stats, init, [([4.1, 4.2], [4.1, 4.2], [ALIVE, BEACHED])] * 2)
    d = _dense(stats, "b")
    assert stats.item("b").expiry is False
    assert stats.item("b").coords()["status"].tolist() == STATUSES
    assert d["count"][0].tolist() == [[0, 2, 2, 0]]


def test_budget_weighted_and_no_cohort_with_expiry(tmp_path):
    """Release-label cohorts with one particle released outside every label
    (no cohort), weights ``[1, 2, 3]`` at quantum 0.5 (``q = [2, 4, 6]``),
    ``N = 2``, 4 steps in one window:

    - p0 (cohort 0): ALIVE, ALIVE, EXPIRED, EXPIRED;
    - p1 (cohort 0): ALIVE, BEACHED, EXPIRED, EXPIRED;
    - p2 (no cohort): ALIVE, ALIVE, EXPIRED, EXPIRED.

    ``count[0, 0] = [0, 3, 1, 0, 4]``, ``no_cohort[0] = [0, 2, 0, 0, 2]``,
    raw ``weight[0, 0] = [0, 8, 4, 0, 12]``, ``no_cohort_weight[0] = [0, 12,
    0, 0, 12]``; the totals are ``3 x 4`` particles and ``12 x 4`` weight
    terms; ``outside`` and ``outside_weight`` stay 0.

    Red on the source with four statuses (``no_cohort`` has 4 entries per
    window and the expired particles add to ``outside``)."""
    section = {
        "windows": {"w": {"every_days": 1.0}},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 5.5, 3.0, 7.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "weights": {"quantum": 0.5, "units": "kg"},
        "items": [_budget(by=["window", "cohort"], weighted=True)],
    }
    lon, lat = [4.0, 4.5, 6.2], [5.0, 5.0, 5.0]
    stats, init = synth.hand_set(tmp_path, section, lon, lat, [0, 0, 0], max_age_steps=2,
                                 particle_weights=np.array([1.0, 2.0, 3.0]))
    tracks.drive(stats, init, [
        (lon, lat, [ALIVE, ALIVE, ALIVE]),
        (lon, lat, [ALIVE, BEACHED, ALIVE]),
        (lon, lat, [EXPIRED, EXPIRED, EXPIRED]),
        (lon, lat, [EXPIRED, EXPIRED, EXPIRED]),
    ])
    d = _dense(stats, "b")
    assert d["count"][1] == ("window", "cohort", "status")
    assert d["no_cohort"][1] == ("window", "status")
    assert d["count"][0].shape == (1, 1, 5)
    assert d["count"][0][0, 0].tolist() == [0, 3, 1, 0, 4]
    assert d["no_cohort"][0].tolist() == [[0, 2, 0, 0, 2]]
    assert d["weight"][0][0, 0].tolist() == [0, 8, 4, 0, 12]
    assert d["no_cohort_weight"][0].tolist() == [[0, 12, 0, 0, 12]]
    assert int(d["count"][0].sum() + d["no_cohort"][0].sum()) == 3 * 4
    assert int(d["weight"][0].sum() + d["no_cohort_weight"][0].sum()) == 12 * 4
    assert int(d["outside"][0]) == 0 and int(d["outside_weight"][0]) == 0
    shapes = stats.plan.shapes["b"]
    assert shapes["count"][1] == (1, 1, 5)
    assert shapes["no_cohort"][1] == (1, 5)
    assert shapes["no_cohort_weight"][1] == (1, 5)


def _info_budget_line(tmp_path, days, section):
    from kelp.statistics.config import info_lines, parse_statistics

    case = synth.case_2d(n_time=12)
    numerics = NumericsConfig(dt=DT, integrator="euler", temporal_interp=True)
    cfg = AppConfig(mode=case.mode, numerics=numerics, mesh=MeshConfig(type="fesom2"),
                    time=TimeConfig(start_time_idx=0, n_steps=6, max_age_days=days),
                    data=DataConfig(output_path=str(tmp_path / "traj.nc")),
                    statistics=parse_statistics(section, tmp_path))
    (line,) = [ln for ln in info_lines(cfg, case.ds) if "b (budget" in ln]
    return line


@pytest.mark.parametrize("by", [["window"], ["window", "class"]])
def test_budget_info_lines_follow_the_status_axis(tmp_path, by):
    """``kelp info`` builds the item with ``expiry`` from ``time.max_age_days``:
    with the key the bins (and the bytes of ``count`` and ``no_cohort``) are
    those of five statuses, without it those of four.  (``kelp info`` cannot
    size a ``cohort`` item without the seeds; the ``no_cohort`` shape is
    pinned by the set's plan in the weighted test above.)

    Red on the source with four statuses (the two lines are equal)."""
    section = {"windows": {"w": {"every_days": 1.0}}, "items": [_budget(by=by)]}
    if "class" in by:
        section["classes"] = {"count": 3, "seed": 7}
    lines = {k: _info_budget_line(tmp_path, days, section)
             for k, days in (("with", 2 * DT / 86400.0), ("without", None))}
    bins = {k: int(re.search(r"(\d+) bins", ln).group(1)) for k, ln in lines.items()}
    assert bins["with"] * 4 == bins["without"] * 5, lines
    nbytes = {k: int(re.search(r"(\d+) B$", ln).group(1)) for k, ln in lines.items()}
    assert nbytes["with"] - nbytes["without"] == 8 * (bins["with"] - bins["without"]), lines


def _hand_steps(lon, lat, statuses, release):
    """The every-step view of a resting hand-driven set (positions fixed)."""
    st1 = np.asarray(statuses, dtype=np.int32)
    n_steps, n_part = st1.shape
    rel = np.asarray(release, dtype=np.int64)
    st0 = np.empty_like(st1)
    for g in range(n_steps):
        prev = st1[g - 1] if g > 0 else np.full(n_part, NOT_RELEASED, dtype=np.int32)
        st0[g] = np.where((prev == NOT_RELEASED) & (g >= rel), ALIVE, prev)
    lon2 = np.broadcast_to(np.asarray(lon, dtype=np.float64), (n_steps, n_part)).copy()
    lat2 = np.broadcast_to(np.asarray(lat, dtype=np.float64), (n_steps, n_part)).copy()
    z2 = np.zeros((n_steps, n_part))
    return dict(status0=st0, status1=st1, lon0=lon2, lat0=lat2, z0=z2, lon1=lon2.copy(),
                lat1=lat2.copy(), z1=z2.copy(), moved=np.zeros((n_steps, n_part), dtype=bool),
                release_step=rel, release_lon=np.asarray(lon, dtype=np.float64),
                release_lat=np.asarray(lat, dtype=np.float64), release_z=np.zeros(n_part))


def test_budget_store_equals_the_oracle_with_expiry(tmp_path):
    """The weighted ``by: [window, cohort, class]`` budget of a hand-driven
    store with expired particles equals the oracle's every-step count with
    the five-entry status axis (``oracle(..., expiry=True)``), array for
    array and coordinate for coordinate."""
    from kelp.statistics.store import read_generation
    from tests import _stats_oracle as O

    section = {
        "windows": {"w": {"every_days": 2.0 / 24.0}},
        "grids": {"g": {"lonlat": {"lon": [3.0, 7.0, 0.5], "lat": [3.0, 7.0, 0.5]}}},
        "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 5.5, 3.0, 7.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "classes": {"count": 2, "seed": 5},
        "weights": {"quantum": 0.5, "units": "kg"},
        "items": [_budget(by=["window", "cohort", "class"], weighted=True)],
    }
    lon, lat = [4.0, 4.5, 6.2, 5.0], [5.0, 5.0, 5.0, 5.0]
    release = [0, 0, 0, 2]
    weights = np.array([1.0, 2.0, 3.0, 1.5])
    track = [
        [ALIVE, ALIVE, ALIVE, NOT_RELEASED],
        [ALIVE, BEACHED, ALIVE, NOT_RELEASED],
        [EXPIRED, EXPIRED, EXPIRED, ALIVE],
        [EXPIRED, EXPIRED, EXPIRED, OUTSIDE],
        [EXPIRED, EXPIRED, EXPIRED, OUTSIDE],
    ]
    store = tmp_path / "b.zarr"
    stats, init = synth.hand_set(tmp_path, section, lon, lat, release, max_age_steps=2,
                                 particle_weights=weights, output_path=str(store))
    tracks.drive(stats, init, [(lon, lat, st) for st in track])
    stats.commit(len(track) - 1)
    gen = read_generation(str(store))
    orc = O.oracle(section, _hand_steps(lon, lat, track, release),
                   clock_attrs=gen["root_attrs"], planned_steps=10, particle_offset=0,
                   three_d=False, reason=None, particle_weights=weights, expiry=True)
    want = orc["dense"]["b"]
    got = gen["dense"]["b"]
    assert sorted(got) == sorted(want)
    for name, (arr, dims) in want.items():
        assert tuple(got[name][1]) == tuple(dims), name
        np.testing.assert_array_equal(got[name][0], arr, err_msg=name)
    assert orc["coords"]["b"]["status"].tolist() == STATUSES_EXPIRY
    assert gen["coords"]["b"]["status"][0].tolist() == STATUSES_EXPIRY
    assert int(want["count"][0][..., 4].sum() + want["no_cohort"][0][:, 4].sum()) == 3 * 3


# ---------------------------------------------------------------------------
# the test helper
# ---------------------------------------------------------------------------

def test_hand_set_merges_the_max_age_into_the_callers_time(tmp_path, monkeypatch):
    """``hand_set(max_age_steps=..., time=TimeConfig(...))`` keeps the other
    keys of the caller's ``time`` section and sets ``max_age_days``.

    Red on the helper that replaces the caller's section (``n_steps`` lost)."""
    seen = {}
    real = synth.stats_for

    def spy(*args, **kw):
        seen["time"] = kw.get("time")
        return real(*args, **kw)

    monkeypatch.setattr(synth, "stats_for", spy)
    section = {"windows": {"w": {"every_days": 1.0}}, "items": [_budget()]}
    synth.hand_set(tmp_path, section, [4.1], [4.1], [0], max_age_steps=2,
                   time=TimeConfig(start_time_idx=1, n_steps=7))
    assert seen["time"].start_time_idx == 1
    assert seen["time"].n_steps == 7
    assert seen["time"].max_age_days == pytest.approx(2 * DT / 86400.0)
