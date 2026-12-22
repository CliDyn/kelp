"""The ``budget`` item and the end record next to the module statuses.

A run whose modules declare SURFACED (6), SETTLED (7) or RETIRED (8) holds
these statuses besides the statuses 0-5.  The ``budget`` item then has one
entry per declared module status on its ``status`` axis, after the axis of a
run without them (``not_released``, ``alive``, ``beached``, ``outside`` and
``expired`` with ``time.max_age_days``), so for every window the sum over the
statuses (and ``no_cohort``) is again the number of particles times the
sampled step ends of the window.

The end record (``statistics.end_record: true``) writes an end for every
change of a released particle into a status outside the mobile set (ALIVE,
SURFACED), with the code of the status's label in ``end_status_codes`` (which
gains ``settled`` and ``retired`` when they are declared, never
``surfaced``), and clears it for every change from the immobile set (BEACHED,
SETTLED) into the mobile set, counting a resuspension.  A change between
ALIVE and SURFACED leaves the record alone.

Nothing in this version of KELP sets a module status, so the sets are driven
by hand (``tests/_status_stats.hand`` and ``drive_steps``) with statuses put
in place.  Each test names in its docstring the faulty implementation
(mutant) that turns it red.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.particles import ParticleStatus as S
from kelp.engine import registry
from kelp.statistics.read import open_statistics
from tests import _status_stats as ss
from tests._module_probe import Outcomes

NR, ALIVE, BEACHED, OUTSIDE = int(S.NOT_RELEASED), int(S.ALIVE), int(S.BEACHED), int(S.OUTSIDE)
EXPIRED, SURFACED, SETTLED, RETIRED = (int(S.EXPIRED), int(S.SURFACED), int(S.SETTLED),
                                       int(S.RETIRED))

BUDGET_1_3_1 = ["not_released", "alive", "beached", "outside"]
END_1_3_1 = ["none", "beached", "outside"]
#: Modules that declare SETTLED (7) only.
SETTLED_ONLY = {"outcomes": {"bottom": "to_settled"}}
#: The label of each status code on the axis of a ``budget`` item.
LABEL = {NR: "not_released", ALIVE: "alive", BEACHED: "beached", OUTSIDE: "outside",
         EXPIRED: "expired", SURFACED: "surfaced", SETTLED: "settled", RETIRED: "retired"}


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with :class:`Outcomes` and no other runtime module."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Outcomes)
    return monkeypatch


def _budget_section(**item):
    return {"windows": {"w": {"every_days": 1.0}},
            "items": [dict({"name": "b", "type": "budget", "by": ["window"], "window": "w"},
                           **item)]}


def _dense(stats, name):
    return {k: v.data for k, v in stats.item(name).commit().items()}


# ---------------------------------------------------------------------------
# budget
# ---------------------------------------------------------------------------

def test_budget_coordinate(tmp_path, sandbox):
    """The ``status`` axis: with SURFACED, SETTLED and RETIRED declared and
    ``time.max_age_days`` set, ``not_released alive beached outside expired
    surfaced settled retired``; with SETTLED alone and no maximum age,
    ``not_released alive beached outside settled``; without module statuses
    the axis of a run without modules, with and without the maximum age.
    ``budget_statuses`` gives each label with its status code.

    Mutant: the axis of a run without modules (the module statuses ignored):
    red at the first set (five or four entries)."""
    from kelp.statistics.budget import STATUSES, STATUSES_EXPIRY, budget_statuses

    want = {
        ("all", True): BUDGET_1_3_1 + ["expired", "surfaced", "settled", "retired"],
        ("settled", False): BUDGET_1_3_1 + ["settled"],
        ("none", False): BUDGET_1_3_1,
        ("none", True): BUDGET_1_3_1 + ["expired"],
    }
    modules = {"all": ss.ALL_THREE, "settled": SETTLED_ONLY, "none": None}
    for (key, expiry), labels in want.items():
        stats, _ = ss.hand(tmp_path / f"{key}_{expiry}", _budget_section(), [4.1], [4.1], [0],
                           modules=modules[key], max_age_steps=3 if expiry else None)
        item = stats.item("b")
        assert item.coords()["status"].tolist() == labels, (key, expiry)
        got = budget_statuses(expiry, item.declared)
        assert [lab for lab, _ in got] == labels
        assert all(LABEL[code] == lab for lab, code in got)
    assert budget_statuses(False, ()) == tuple(zip(STATUSES, (NR, ALIVE, BEACHED, OUTSIDE)))
    assert [lab for lab, _ in budget_statuses(True, ())] == list(STATUSES_EXPIRY)
    assert STATUSES == tuple(BUDGET_1_3_1) and STATUSES_EXPIRY == tuple(BUDGET_1_3_1 + ["expired"])


#: Statuses of the 8 particles over 4 steps of the row-sum test (rows: steps).
#: p3 is released at step 2; p7 has no cohort.
ROW_SUM_STATUSES = [
    [ALIVE, ALIVE, SURFACED, NR, ALIVE, ALIVE, BEACHED, SURFACED],
    [SURFACED, SETTLED, RETIRED, NR, OUTSIDE, ALIVE, BEACHED, SURFACED],
    [SURFACED, SETTLED, RETIRED, ALIVE, OUTSIDE, EXPIRED, SETTLED, RETIRED],
    [ALIVE, SETTLED, RETIRED, BEACHED, OUTSIDE, EXPIRED, ALIVE, RETIRED],
]


def test_budget_row_sum_with_module_statuses(tmp_path, sandbox):
    """8 particles over 4 steps of one hour, windows of two hours, ``by:
    [window, cohort]`` with release-label cohorts (p7 released outside every
    label: no cohort), SURFACED, SETTLED and RETIRED declared, a maximum age
    set: every status 0-8 occurs, ``not_released`` before p3's release at
    step 2.  Per window the row sum ``count.sum() + no_cohort.sum()`` is 8
    times the window's sampled step ends, ``outside`` stays 0, and the total
    of each status is its number of particle step ends.

    Red on the source without module statuses on the axis: the axis has no
    ``surfaced``, ``settled``, ``retired``, and the particles holding them
    land in the scalar ``outside`` (the row sum of each window falls short)."""
    section = {
        "windows": {"w": {"every_days": 2.0 / 24.0}},
        "grids": ss.GRID,
        "labels": {"reg": {"grid": "g", "boxes": {"west": [3.0, 5.5, 3.0, 7.0]}}},
        "cohorts": {"by": ["release_label"], "release_label": {"labels": "reg"}},
        "items": [{"name": "b", "type": "budget", "by": ["window", "cohort"], "window": "w"}],
    }
    lon = [4.0, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 6.2]
    lat = [5.0] * 8
    store = tmp_path / "b.zarr"
    stats, init = ss.hand(tmp_path, section, lon, lat, [0, 0, 0, 2, 0, 0, 0, 0],
                          modules=ss.ALL_THREE, max_age_steps=3, output_path=str(store))
    ss.drive_steps(stats, init, [{"lon": lon, "lat": lat, "status": st}
                                 for st in ROW_SUM_STATUSES])
    stats.commit(3)
    ds = open_statistics(str(store)).items["b"]
    labels = ds.coords["status"].values.tolist()
    assert labels == BUDGET_1_3_1 + ["expired", "surfaced", "settled", "retired"]
    steps = ds["steps_in_window"].values
    assert steps.sum() == 4 and steps.size >= 2
    per_window = (ds["count"].sum(("cohort", "status")).values
                  + ds["no_cohort"].sum("status").values)
    np.testing.assert_array_equal(per_window, 8 * steps)
    assert int(ds["outside"]) == 0
    total = ds["count"].sum(("window", "cohort")) + ds["no_cohort"].sum("window")
    flat = [code for row in ROW_SUM_STATUSES for code in row]
    for code, lab in LABEL.items():
        assert int(total.sel(status=lab)) == flat.count(code), lab
    # p7 (no cohort): SURFACED twice, RETIRED twice
    nc = ds["no_cohort"].sum("window")
    assert int(nc.sel(status="surfaced")) == 2 and int(nc.sel(status="retired")) == 2
    assert int(nc.sum()) == 4


def test_budget_table_formed_in_start(tmp_path, sandbox):
    """A set built by ``build_statistics_set`` (the item's flags set after
    its construction) next to modules that declare SURFACED: one SURFACED
    particle at the step end lands in ``surfaced``; ``outside`` stays 0.

    Mutant: the status table of the item formed in ``__init__`` (from the
    flags of the class, before they are set): the SURFACED particle is
    dropped to ``outside`` (red)."""
    stats, init = ss.hand(tmp_path, _budget_section(), [4.1, 4.2], [4.1, 4.1], [0, 0],
                          modules=ss.SURFACED_ONLY)
    assert stats.item("b").declared == (SURFACED,)
    ss.drive_steps(stats, init, [{"lon": [4.1, 4.2], "lat": [4.1, 4.1],
                                  "status": [SURFACED, ALIVE]}])
    labels = stats.item("b").coords()["status"].tolist()
    assert labels == BUDGET_1_3_1 + ["surfaced"]
    d = _dense(stats, "b")
    assert d["count"].tolist() == [[0, 1, 0, 0, 1]]
    assert int(d["outside"]) == 0


# ---------------------------------------------------------------------------
# end record
# ---------------------------------------------------------------------------

#: One particle per case of the end record: its statuses and reasons over 4 steps.
END_CASES = {
    "alive_to_settled": ([ALIVE, ALIVE, SETTLED, SETTLED], [0, 0, 4, 4]),
    "alive_to_retired": ([ALIVE, RETIRED, RETIRED, RETIRED], [0, 3, 3, 3]),
    "surfaced_to_outside": ([SURFACED, OUTSIDE, OUTSIDE, OUTSIDE], [3, 2, 2, 2]),
    "surfaced_to_beached": ([SURFACED, SURFACED, BEACHED, BEACHED], [3, 3, 1, 1]),
    "surfaced_to_expired": ([SURFACED, SURFACED, SURFACED, EXPIRED], [3, 3, 3, 0]),
    "alive_surfaced_alive": ([ALIVE, SURFACED, ALIVE, ALIVE], [0, 3, 0, 0]),
    "settled_to_alive": ([SETTLED, ALIVE, ALIVE, ALIVE], [4, 0, 0, 0]),
    "settled_to_surfaced": ([SETTLED, SURFACED, SURFACED, SURFACED], [4, 3, 3, 3]),
    "beached_to_retired": ([BEACHED, BEACHED, RETIRED, RETIRED], [1, 1, 3, 3]),
}
#: The expected record of each case: (end_n, end_status label, end_reason,
#: step of the end position or None, resuspensions).
END_WANT = {
    "alive_to_settled": (3, "settled", 4, 2, 0),
    "alive_to_retired": (2, "retired", 3, 1, 0),
    "surfaced_to_outside": (2, "outside", 2, 1, 0),
    "surfaced_to_beached": (3, "beached", 1, 2, 0),
    "surfaced_to_expired": (4, "expired", 0, 3, 0),
    "alive_surfaced_alive": (-1, "none", 0, None, 0),
    "settled_to_alive": (-1, "none", 0, None, 1),
    "settled_to_surfaced": (-1, "none", 0, None, 1),
    "beached_to_retired": (3, "retired", 3, 2, 0),
}


def _end_section():
    return {"grids": ss.GRID, "end_record": True,
            "items": [{"name": "n", "type": "counts", "grid": "g", "by": ["cell"]}]}


def test_end_record_module_ends(tmp_path, sandbox):
    """One particle per case, SURFACED, SETTLED and RETIRED declared, a
    maximum age set, reasons tracked; positions move by 0.01 degrees per step
    so the end position names its step:

    - ALIVE -> SETTLED at step 2: ``end_n = 3``, ``settled``, its reason;
    - ALIVE -> RETIRED at step 1: ``end_n = 2``, ``retired``;
    - SURFACED -> OUTSIDE / BEACHED / EXPIRED: an end with the label;
    - ALIVE -> SURFACED -> ALIVE: no end (``end_n = -1``);
    - SETTLED -> ALIVE and SETTLED -> SURFACED: the end of step 0 cleared,
      one resuspension;
    - BEACHED -> RETIRED: the beached end of step 0 replaced by the
      retirement (``end_n = 3``).

    Red on the source without module statuses (ends only from ALIVE and the
    literal codes 1-3: ``end_n`` -1 for every module case).  Mutants:
    ``end_n = g`` (every ``end_n`` one less); a change between ALIVE and
    SURFACED as an end (``alive_surfaced_alive`` keeps ``end_n = 2``);
    the literal codes 1/2/3 for every end (``settled`` and ``retired`` give
    a wrong code)."""
    names = list(END_CASES)
    n = len(names)
    lon0 = np.array([3.5 + 0.3 * i for i in range(n)])
    lat0 = np.full(n, 5.0)
    store = tmp_path / "end.zarr"
    stats, init = ss.hand(tmp_path, _end_section(), lon0, lat0, [0] * n,
                          modules=ss.ALL_THREE, max_age_steps=3, track_reason=True,
                          output_path=str(store))
    steps = []
    for g in range(4):
        steps.append({"lon": lon0 + 0.01 * (g + 1), "lat": lat0 - 0.01 * (g + 1),
                      "status": [END_CASES[k][0][g] for k in names],
                      "reason": [END_CASES[k][1][g] for k in names]})
    ss.drive_steps(stats, init, steps)
    stats.commit(3)
    res = open_statistics(str(store))
    codes = list(res.attrs["end_status_codes"])
    assert codes == END_1_3_1 + ["expired", "settled", "retired"]
    t = res.table("_set")
    for i, k in enumerate(names):
        end_n, lab, reason, at, resusp = END_WANT[k]
        assert int(t["end_n"].values[i]) == end_n, k
        assert int(t["end_status"].values[i]) == codes.index(lab), k
        assert int(t["end_reason"].values[i]) == reason, k
        assert int(t["resuspensions"].values[i]) == resusp, k
        if at is None:
            assert math.isnan(t["end_lon"].values[i]) and math.isnan(t["end_lat"].values[i]), k
        else:
            assert t["end_lon"].values[i] == steps[at]["lon"][i], k
            assert t["end_lat"].values[i] == steps[at]["lat"][i], k
            assert t["end_z"].values[i] == 0.0, k


def test_end_record_labels(tmp_path, sandbox):
    """``end_status_codes``: with SURFACED alone ``none beached outside``
    (and ``expired`` with a maximum age; never ``surfaced``); with SURFACED,
    SETTLED and RETIRED ``+ settled retired``; without module statuses the
    lists of a run without modules.  The store's root attribute equals the
    property of the set's records; ``end_status_labels`` gives the same.

    Mutant: ``surfaced`` listed among the end labels: red at the first set."""
    from kelp.statistics.records import (END_STATUS, END_STATUS_EXPIRY, SetRecords,
                                         end_status_labels)

    cases = [
        (ss.SURFACED_ONLY, False, END_1_3_1),
        (ss.SURFACED_ONLY, True, END_1_3_1 + ["expired"]),
        (ss.ALL_THREE, False, END_1_3_1 + ["settled", "retired"]),
        (ss.ALL_THREE, True, END_1_3_1 + ["expired", "settled", "retired"]),
        (ss.RETIRED_ONLY, False, END_1_3_1 + ["retired"]),
        (SETTLED_ONLY, True, END_1_3_1 + ["expired", "settled"]),
        (None, False, END_1_3_1),
        (None, True, END_1_3_1 + ["expired"]),
    ]
    for i, (modules, expiry, want) in enumerate(cases):
        store = tmp_path / f"e{i}.zarr"
        stats, init = ss.hand(tmp_path / f"c{i}", _end_section(), [4.1], [4.1], [0],
                              modules=modules, max_age_steps=3 if expiry else None,
                              output_path=str(store))
        assert list(stats._records.end_status_codes) == want, (modules, expiry)
        assert list(end_status_labels(expiry, stats.declared)) == want
        ss.drive_steps(stats, init, [{"lon": [4.1], "lat": [4.1], "status": [ALIVE]}])
        stats.commit(0)
        assert list(open_statistics(str(store)).attrs["end_status_codes"]) == want
    assert end_status_labels(False, ()) == END_STATUS == tuple(END_1_3_1)
    assert end_status_labels(True, ()) == END_STATUS_EXPIRY == tuple(END_1_3_1 + ["expired"])
    assert SetRecords(declared=(SURFACED, SETTLED, RETIRED)).end_status_codes == tuple(
        END_1_3_1 + ["settled", "retired"])


def test_end_record_1_3_1_transitions_unchanged(tmp_path, sandbox):
    """The sequence of ``test_end_record_expired`` (``tests/
    test_statistics_expiry_core.py``) next to modules that declare SURFACED,
    SETTLED and RETIRED: p0 ALIVE -> EXPIRED in step 2, p1 (released at 1)
    BEACHED in step 1 and EXPIRED in step 3; plus p2 ALIVE -> BEACHED ->
    ALIVE (cleared, one resuspension) and p3 ALIVE -> OUTSIDE.  The codes of
    ``beached``, ``outside`` and ``expired`` stay 1, 2 and 3.

    Mutant: the module labels put before ``expired`` (``expired`` at code
    5): red at ``end_status_codes`` (and at ``end_status``)."""
    store = tmp_path / "end.zarr"
    stats, init = ss.hand(tmp_path, _end_section(), [4.1, 4.6, 5.1, 5.6],
                          [4.1, 4.6, 5.1, 5.6], [0, 1, 0, 0], modules=ss.ALL_THREE,
                          max_age_steps=2, output_path=str(store))
    rows = [
        ([4.2, 4.6, 5.2, 5.7], [4.2, 4.6, 5.2, 5.7], [ALIVE, NR, BEACHED, OUTSIDE]),
        ([4.3, 4.7, 5.2, 5.7], [4.3, 4.7, 5.2, 5.7], [ALIVE, BEACHED, ALIVE, OUTSIDE]),
        ([4.3, 4.7, 5.3, 5.7], [4.3, 4.7, 5.3, 5.7], [EXPIRED, BEACHED, ALIVE, OUTSIDE]),
        ([4.3, 4.7, 5.4, 5.7], [4.3, 4.7, 5.4, 5.7], [EXPIRED, EXPIRED, ALIVE, OUTSIDE]),
    ]
    ss.drive_steps(stats, init, [{"lon": lo, "lat": la, "status": st} for lo, la, st in rows])
    stats.commit(3)
    res = open_statistics(str(store))
    t = res.table("_set")
    assert res.attrs["end_status_codes"] == END_1_3_1 + ["expired", "settled", "retired"]
    assert t["end_n"].values.tolist() == [3, 4, -1, 1]
    assert t["end_status"].values.tolist() == [3, 3, 0, 2]
    assert t["end_lon"].values.tolist()[:2] == [4.3, 4.7]
    assert t["end_lat"].values.tolist()[:2] == [4.3, 4.7]
    assert math.isnan(t["end_lon"].values[2]) and t["end_lon"].values[3] == 5.7
    assert t["resuspensions"].values.tolist() == [0, 0, 1, 0]
