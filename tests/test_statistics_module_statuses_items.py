"""``counts``, ``failures``, ``snapshots`` and the crossing eligibility next to module statuses.

The statuses SURFACED (6), SETTLED (7) and RETIRED (8) exist only in a run
whose modules declare them (the set's ``declared`` codes).  The tests drive
sets by hand (``tests._status_stats.hand`` / ``drive_steps``) with states
that hold them, so every expected number follows from the item rules alone:

- ``counts``: a particle adds 1 when its post-hook status is in the item's
  status set (``status: alive``, ``alive_and_beached`` or a list of names);
- ``failures``: the ``transition`` coordinate grows by the transitions of
  each declared status, in code order (``alive_to_surfaced``,
  ``surfaced_to_alive``, ``surfaced_to_beached``, ``surfaced_to_outside``,
  ``surfaced_to_expired`` with a maximum age; ``alive_to_settled``,
  ``surfaced_to_settled`` when SURFACED is declared too; ``alive_to_retired``,
  ``surfaced_to_retired`` when SURFACED is declared too), each binned at the
  post-hook cell with the post-hook reason;
- ``snapshots``: a particle that reaches an age in a status outside the
  item's set goes to the ``ended`` column of its status (``end_state`` grows
  by the declared statuses the set does not name), so the row sum per age is
  every particle that reached it; the positions table codes are the
  positions of the statuses in ``position_states`` (grown by every declared
  status);
- the crossing eligibility of ``crossings``, ``horizon_crossings`` and
  ``face_transports``: pre-step status mobile (ALIVE or SURFACED), post-hook
  status neither OUTSIDE nor NOT_RELEASED, moved;
- ``sums`` never sums a SURFACED, SETTLED or RETIRED particle.

Without module statuses every coordinate, shape and attribute is that of a
run without modules.  Each test names in its docstring the faulty
implementation (mutant) that turns it red.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.engine import registry
from kelp.statistics import analysis, open_statistics
from kelp.statistics.items import (END_STATES, END_STATES_EXPIRY, POSITION_STATES,
                                   POSITION_STATES_EXPIRY, TRANSITIONS, TRANSITIONS_EXPIRY)
from tests._module_probe import Outcomes
from tests._status_stats import ALL_THREE, GRID, RETIRED_ONLY, SURFACED_ONLY, drive_steps, hand

ALIVE, BEACHED, OUTSIDE = int(S.ALIVE), int(S.BEACHED), int(S.OUTSIDE)
EXPIRED, SURFACED, SETTLED, RETIRED = int(S.EXPIRED), int(S.SURFACED), int(S.SETTLED), int(S.RETIRED)
#: Modules that declare SETTLED (7) alone.
SETTLED_ONLY = {"outcomes": {"bottom": "to_settled"}}
#: Modules that declare no status 6-8 (the default outcomes).
NO_MODULE_STATUS = {"outcomes": {}}


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with :class:`Outcomes` and no other runtime module."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Outcomes)
    return monkeypatch


def _cell(lon, lat):
    """The flat cell index of a position on :data:`GRID` (8 x 8 cells of 0.5
    degrees from 3 E, 3 N; lat-major)."""
    return int((lat - 3.0) // 0.5) * 8 + int((lon - 3.0) // 0.5)


def _dense(stats, name):
    return {k: v.data for k, v in stats.item(name).commit().items()}


def _counts(name, status=None):
    item = {"name": name, "type": "counts", "by": ["cell"], "grid": "g"}
    if status is not None:
        item["status"] = status
    return item


def _snap(name, status=None, **kw):
    item = {"name": name, "type": "snapshots", "by": ["cell"], "grid": "g",
            "ages_days": [3 * 3600.0 / 86400.0], **kw}
    if status is not None:
        item["status"] = status
    return item


# ---------------------------------------------------------------------------
# counts
# ---------------------------------------------------------------------------

def test_counts_status_lists(tmp_path, sandbox):
    """One particle per status 1, 2, 6, 7, 8 in one cell, one step:
    ``[alive, surfaced]`` counts 2, ``[settled]`` 1, ``[alive, beached]``
    (stored ``alive_and_beached``) 2, ``alive`` 1, ``[beached, retired]`` 2;
    the attribute ``status`` is the list of names, or the string of the two
    sets of earlier versions.

    Red on the source that reads the option with ``str(...)`` (a list counts
    ALIVE only: ``[alive, surfaced]`` gives 1, ``[settled]`` 0) and on the
    mutant that keeps the two-string rule in ``Counts.update``."""
    section = {"grids": GRID, "items": [
        _counts("as", ["surfaced", "alive"]), _counts("st", ["settled"]),
        _counts("ab", ["beached", "alive"]), _counts("a"), _counts("a2", "alive"),
        _counts("br", ["retired", "beached"])]}
    n = 5
    stats, init = hand(tmp_path, section, [4.1] * n, [4.1] * n, [0] * n, modules=ALL_THREE)
    drive_steps(stats, init, [{"lon": [4.1] * n, "lat": [4.1] * n,
                               "status": [ALIVE, BEACHED, SURFACED, SETTLED, RETIRED]}])
    c = _cell(4.1, 4.1)
    got = {name: int(_dense(stats, name)["count"][c]) for name in
           ("as", "st", "ab", "a", "a2", "br")}
    assert got == {"as": 2, "st": 1, "ab": 2, "a": 1, "a2": 1, "br": 2}
    assert int(sum(_dense(stats, "as")["count"])) == 2
    attrs = {name: stats.item(name).attrs()["status"] for name in got}
    assert attrs == {"as": ["alive", "surfaced"], "st": ["settled"],
                     "ab": "alive_and_beached", "a": "alive", "a2": "alive",
                     "br": ["beached", "retired"]}


# ---------------------------------------------------------------------------
# failures
# ---------------------------------------------------------------------------

#: The ``failures`` transitions of the declared statuses 6, 7, 8 with a maximum age.
_MODULE_TRANSITIONS_ALL = (
    "alive_to_surfaced", "surfaced_to_alive", "surfaced_to_beached", "surfaced_to_outside",
    "surfaced_to_expired", "alive_to_settled", "surfaced_to_settled", "alive_to_retired",
    "surfaced_to_retired")


def _failures_section():
    return {"grids": GRID, "items": [{"name": "f", "type": "failures", "by": ["cell"],
                                      "grid": "g"}]}


def test_failures_module_transitions(tmp_path, sandbox):
    """``D = (6, 7, 8)`` with a maximum age: the ``transition`` coordinate is
    :data:`TRANSITIONS_EXPIRY` then the nine module transitions in code order.
    Ten particles: eight become SURFACED in step 0 (reason SURFACE_HIT), one
    SETTLED, one BEACHED; in step 1 the SURFACED ones go to ALIVE, BEACHED,
    OUTSIDE, EXPIRED (reason 0), SETTLED, RETIRED or stay, each at its own
    cell.  Each pair is counted once at the post-hook cell of its step with
    the post-hook reason.

    Red on the 1.3.1 transition list (the coordinate keeps five entries and
    the new pairs are not counted) and on the mutant that bins by the
    pre-step reason (``reason0``: ``alive_to_surfaced`` under reason 0,
    ``surfaced_to_expired`` under SURFACE_HIT)."""
    n = 10
    lon0 = [3.1 + 0.5 * i for i in range(n - 2)] + [3.1, 3.6]
    lat0 = [3.1] * (n - 2) + [3.6, 3.6]
    stats, init = hand(tmp_path, _failures_section(), lon0, lat0, [0] * n,
                       modules=ALL_THREE, max_age_steps=2, track_reason=True)
    item = stats.item("f")
    names = item.coords()["transition"].tolist()
    assert names == [t[0] for t in TRANSITIONS_EXPIRY] + list(_MODULE_TRANSITIONS_ALL)
    assert item.coords()["reason"].tolist() == [0, 1, 2, 3, 4]
    # step 0: p0-p7 ALIVE -> SURFACED (surface hit) at their start cells, p8 -> SETTLED,
    # p9 -> BEACHED
    s0 = [SURFACED] * 8 + [SETTLED, BEACHED]
    r0 = [int(R.SURFACE_HIT)] * 8 + [int(R.BOTTOM_HIT), 0]
    # step 1: every particle one row up (lat + 0.5); p0 -> ALIVE, p1 -> BEACHED,
    # p2 -> OUTSIDE (out of bounds), p3 -> EXPIRED (reason cleared), p4 -> SETTLED,
    # p5 -> RETIRED (surface hit), p6, p7 stay SURFACED, p8 stays, p9 stays
    lat1 = [y + 0.5 for y in lat0]
    s1 = [ALIVE, BEACHED, OUTSIDE, EXPIRED, SETTLED, RETIRED, SURFACED, SURFACED,
          SETTLED, BEACHED]
    r1 = [0, 0, int(R.OUT_OF_BOUNDS), 0, int(R.BOTTOM_HIT), int(R.SURFACE_HIT),
          int(R.SURFACE_HIT), int(R.SURFACE_HIT), int(R.BOTTOM_HIT), 0]
    drive_steps(stats, init, [{"lon": lon0, "lat": lat0, "status": s0, "reason": r0},
                              {"lon": lon0, "lat": lat1, "status": s1, "reason": r1}])
    count = _dense(stats, "f")["count"]                          # (cell, transition, reason)
    assert count.shape == (64, len(names), 5)
    want = np.zeros_like(count)
    k = {name: i for i, name in enumerate(names)}
    for p in range(8):
        want[_cell(lon0[p], lat0[p]), k["alive_to_surfaced"], int(R.SURFACE_HIT)] += 1
    want[_cell(lon0[8], lat0[8]), k["alive_to_settled"], int(R.BOTTOM_HIT)] += 1
    want[_cell(lon0[9], lat0[9]), k["alive_to_beached"], 0] += 1
    for p, name in enumerate(("surfaced_to_alive", "surfaced_to_beached",
                              "surfaced_to_outside", "surfaced_to_expired",
                              "surfaced_to_settled", "surfaced_to_retired")):
        want[_cell(lon0[p], lat1[p]), k[name], r1[p]] += 1
    assert np.array_equal(count, want)
    assert int(count[:, k["surfaced_to_expired"], 0].sum()) == 1
    assert int(count[:, k["alive_to_surfaced"], int(R.SURFACE_HIT)].sum()) == 8


def test_failures_transitions_of_each_declared_set(tmp_path, sandbox):
    """The coordinate per declared set: SURFACED alone without a maximum age
    (no ``surfaced_to_expired``); SETTLED alone (``alive_to_settled`` only, no
    ``surfaced_*``); RETIRED alone; all three without a maximum age.  An
    ALIVE -> RETIRED particle is counted under ``alive_to_retired``.

    Red on the mutant that lists the expiry pair always (SURFACED alone gets
    ``surfaced_to_expired``) and on the one that lists the ``surfaced_to_*``
    pairs of SETTLED and RETIRED without SURFACED."""
    base = [t[0] for t in TRANSITIONS]
    cases = {
        "s": (SURFACED_ONLY, base + ["alive_to_surfaced", "surfaced_to_alive",
                                     "surfaced_to_beached", "surfaced_to_outside"]),
        "t": (SETTLED_ONLY, base + ["alive_to_settled"]),
        "r": (RETIRED_ONLY, base + ["alive_to_retired"]),
        "a": (ALL_THREE, base + ["alive_to_surfaced", "surfaced_to_alive",
                                 "surfaced_to_beached", "surfaced_to_outside",
                                 "alive_to_settled", "surfaced_to_settled",
                                 "alive_to_retired", "surfaced_to_retired"]),
    }
    for key, (modules, want) in cases.items():
        stats, init = hand(tmp_path / key, _failures_section(), [4.1], [4.1], [0],
                           modules=modules)
        assert stats.item("f").coords()["transition"].tolist() == want, key
        if key == "r":
            drive_steps(stats, init, [{"lon": [4.1], "lat": [4.1], "status": [RETIRED]}])
            count = _dense(stats, "f")["count"]
            assert int(count[_cell(4.1, 4.1), want.index("alive_to_retired")]) == 1
            assert int(count.sum()) == 1


def test_failures_without_module_statuses(tmp_path, sandbox):
    """Without modules, and with modules that declare no status 6-8, the
    ``transition`` coordinate is exactly :data:`TRANSITIONS` (with a maximum
    age :data:`TRANSITIONS_EXPIRY`) and the shape is the one of earlier
    versions.

    Red on the mutant that appends the module transitions whatever is
    declared."""
    for i, modules in enumerate((None, NO_MODULE_STATUS)):
        for max_age in (None, 3):
            stats, _ = hand(tmp_path / f"{i}_{max_age}", _failures_section(), [4.1], [4.1],
                            [0], modules=modules, max_age_steps=max_age)
            assert stats.declared == ()
            want = TRANSITIONS if max_age is None else TRANSITIONS_EXPIRY
            item = stats.item("f")
            assert item.coords()["transition"].tolist() == [t[0] for t in want]
            assert _dense(stats, "f")["count"].shape == (64, len(want))


# ---------------------------------------------------------------------------
# snapshots
# ---------------------------------------------------------------------------

#: The statuses of the seven particles at the age, and those of earlier steps.
_SEVEN = [ALIVE, BEACHED, OUTSIDE, EXPIRED, SURFACED, SETTLED, RETIRED]


def _seven(stats, init, statuses=_SEVEN):
    """Steps 0, 1 ALIVE, step 2 (age 3 steps) in ``statuses``, all at 4.1 E 4.1 N."""
    n = len(statuses)
    pos = {"lon": [4.1] * n, "lat": [4.1] * n}
    drive_steps(stats, init, [dict(pos, status=[ALIVE] * n), dict(pos, status=[ALIVE] * n),
                              dict(pos, status=list(statuses))])


def _row(d):
    return int(d["count"].sum()) + int(d["outside"].sum()) + int(d["ended"].sum())


def test_snapshots_row_sum_with_module_statuses(tmp_path, sandbox):
    """Seven particles reach the age with the statuses 1, 2, 3, 5, 6, 7, 8,
    ``D = (6, 7, 8)`` with a maximum age.  ``status: alive``: ``count`` 1 and
    ``ended`` ``beached outside expired surfaced settled retired`` 1 each;
    ``[alive, surfaced]``: ``count`` 2 and ``ended`` without ``surfaced``;
    ``alive_and_beached``: ``count`` 2 and the ``beached`` column 0; ``[alive,
    surfaced, settled, retired]``: ``count`` 4 and ``ended`` ``beached outside
    expired``.  The row sum is 7 in every variant.

    Red on the source without the module columns (6-8 fall in no column: the
    row sum is 4) and on the mutant that forms ``end_state`` without the
    declared statuses the set does not name."""
    section = {"grids": GRID, "items": [
        _snap("a"), _snap("as", ["alive", "surfaced"]), _snap("ab", "alive_and_beached"),
        _snap("all", ["alive", "surfaced", "settled", "retired"])]}
    stats, init = hand(tmp_path, section, [4.1] * 7, [4.1] * 7, [0] * 7,
                       modules=ALL_THREE, max_age_steps=2)
    _seven(stats, init)
    want = {
        "a": (1, ["beached", "outside", "expired", "surfaced", "settled", "retired"],
              [1, 1, 1, 1, 1, 1]),
        "as": (2, ["beached", "outside", "expired", "settled", "retired"], [1, 1, 1, 1, 1]),
        "ab": (2, ["beached", "outside", "expired", "surfaced", "settled", "retired"],
               [0, 1, 1, 1, 1, 1]),
        "all": (4, ["beached", "outside", "expired"], [1, 1, 1]),
    }
    for name, (count, end_state, ended) in want.items():
        d = _dense(stats, name)
        assert int(d["count"][_cell(4.1, 4.1), 0]) == count, name
        assert stats.item(name).coords()["end_state"].tolist() == end_state, name
        assert d["ended"].tolist() == [ended], name
        assert _row(d) == 7, name


def test_snapshot_codes_by_list(tmp_path, sandbox):
    """``per_particle``: the positions table codes of the seven particles are
    the positions of their statuses in ``position_states`` (``not_reached
    alive beached outside expired surfaced settled retired``: 1 ... 7);
    without a maximum age ``surfaced`` is 4, and with SURFACED alone the
    list ends at ``surfaced``.

    Red on the source with the nested ``where`` of four codes (6-8 get 0,
    ``not_reached``)."""
    stats, init = hand(tmp_path / "e", {"grids": GRID, "items": [_snap("s", per_particle=True)]},
                       [4.1] * 7, [4.1] * 7, [0] * 7, modules=ALL_THREE, max_age_steps=2)
    _seven(stats, init)
    names = ["not_reached", "alive", "beached", "outside", "expired", "surfaced", "settled",
             "retired"]
    assert stats.item("s").attrs()["position_states"] == names
    assert stats.item("s").write_open_state()["state"].data[:, 0].tolist() == [
        1, 2, 3, 4, 5, 6, 7]
    six = [ALIVE, BEACHED, OUTSIDE, SURFACED, SETTLED, RETIRED]
    stats, init = hand(tmp_path / "n", {"grids": GRID, "items": [_snap("s", per_particle=True)]},
                       [4.1] * 6, [4.1] * 6, [0] * 6, modules=ALL_THREE)
    _seven(stats, init, six)
    assert stats.item("s").attrs()["position_states"] == [
        "not_reached", "alive", "beached", "outside", "surfaced", "settled", "retired"]
    assert stats.item("s").write_open_state()["state"].data[:, 0].tolist() == [
        1, 2, 3, 4, 5, 6]
    stats, init = hand(tmp_path / "s", {"grids": GRID, "items": [_snap("s", per_particle=True)]},
                       [4.1] * 2, [4.1] * 2, [0] * 2, modules=SURFACED_ONLY)
    _seven(stats, init, [ALIVE, SURFACED])
    assert stats.item("s").attrs()["position_states"] == [
        "not_reached", "alive", "beached", "outside", "surfaced"]
    assert stats.item("s").write_open_state()["state"].data[:, 0].tolist() == [1, 4]
    assert stats.item("s").write_open_state()["state"].data.dtype == np.int8


def test_snapshot_tables_formed_after_the_flags(tmp_path, sandbox):
    """A set built by ``build_statistics_set`` constructs each item first and
    sets ``expiry`` and ``declared`` after; the item's shapes (as ``kelp
    info`` reads them, before ``begin``) and its codes and ``ended`` columns
    (after ``begin``) follow the flags.

    Red on the mutant that forms the status lookup tables in ``__init__``
    (the tables of a run without modules: the codes of 6-8 are 0 and they
    reach no ``ended`` column) and on the one that reads the shapes from
    those tables."""
    from kelp.core.config import NumericsConfig
    from tests import _stats_synth as synth
    section = {"grids": GRID, "items": [_snap("s", ["alive", "surfaced"], per_particle=True)]}
    case = synth.case_2d(n_time=4)
    numerics = NumericsConfig(dt=3600.0, integrator="euler", temporal_interp=True)
    built = synth.stats_for(section, case, tmp_path / "b", n_particles=4, planned_steps=10,
                            numerics=numerics, modules=ALL_THREE)
    item = built.item("s")
    assert item.declared == (6, 7, 8) and item.expiry is False
    sh = item.shapes(windows={}, cohort_table=None, three_d=False, track_reason=False)
    assert sh["ended"][1] == (1, 4)                       # beached outside settled retired
    stats, init = hand(tmp_path / "h", section, [4.1] * 4, [4.1] * 4, [0] * 4,
                       modules=ALL_THREE)
    _seven(stats, init, [ALIVE, SURFACED, SETTLED, RETIRED])
    assert stats.item("s").write_open_state()["state"].data[:, 0].tolist() == [1, 4, 5, 6]
    d = _dense(stats, "s")
    assert d["ended"].tolist() == [[0, 0, 1, 1]]
    assert int(d["count"].sum()) == 2


def test_snapshot_status_attribute(tmp_path, sandbox):
    """``snapshots`` with ``status: [alive, surfaced]`` writes the attribute
    ``status`` as the list ``["alive", "surfaced"]`` (in the store too), with
    ``alive_and_beached`` the string; a SURFACED particle under ``[alive,
    surfaced]`` adds to ``count`` and nothing to ``ended``.

    Red on the mutant that reads the option with ``str(...)`` in
    ``Snapshots.__init__`` (the attribute is the text of a tuple, SURFACED is
    not counted) and on the one that applies the end lookup to every matched
    particle with a table that maps SURFACED to a column (``ended`` gains 1:
    the row sum is 3 for 2 particles)."""
    store = tmp_path / "s.zarr"
    section = {"grids": GRID, "items": [_snap("as", ["alive", "surfaced"]),
                                        _snap("ab", "alive_and_beached")]}
    stats, init = hand(tmp_path, section, [4.1] * 2, [4.1] * 2, [0] * 2,
                       modules=ALL_THREE, output_path=str(store))
    _seven(stats, init, [ALIVE, SURFACED])
    assert stats.item("as").attrs()["status"] == ["alive", "surfaced"]
    assert stats.item("ab").attrs()["status"] == "alive_and_beached"
    d = _dense(stats, "as")
    assert int(d["count"].sum()) == 2
    assert int(d["ended"].sum()) == 0 and _row(d) == 2
    stats.commit(2)
    res = open_statistics(str(store))
    assert list(res.items["as"].attrs["status"]) == ["alive", "surfaced"]
    assert res.items["ab"].attrs["status"] == "alive_and_beached"


# ---------------------------------------------------------------------------
# the crossing eligibility
# ---------------------------------------------------------------------------

#: The meridian 4.5 E from 3 N to 7 N.
_LINE = {"name": "m", "coords": [[4.5, 3.0], [4.5, 7.0]]}
_FGRID = {"lonlat": {"lon": [3, 7, 0.5], "lat": [3, 7, 0.5]}}


@pytest.mark.parametrize("lifts", [True, False], ids=["settled-released", "settled-stay"])
def test_crossing_eligibility_mobile(tmp_path, sandbox, monkeypatch, lifts):
    """One 3-D set with a ``crossings`` item (the meridian 4.5 E), a
    ``horizon_crossings`` item (20 m) and a ``face_transports`` item, each with
    its row stream or faces.  Step 0: p0 and p5 become SURFACED and p1 and
    p2 SETTLED where they stand.  Step 1, each particle from 4.1 E to 4.9 E
    (p1 stays): p0 SURFACED -> SURFACED (counted), p1 SETTLED -> SETTLED not
    moved, p2 SETTLED -> ALIVE lifted from 25 m to 15 m where it stands
    (counted upward through the horizon in a run whose modules release settled
    particles, in any other not), p3 ALIVE ->
    RETIRED (counted), p4 ALIVE -> OUTSIDE (not counted), p5 SURFACED ->
    SETTLED (counted), p6 ALIVE -> ALIVE (counted), p7 ALIVE -> SURFACED up
    from 25 m to 0 m (counted on the line and upward through the horizon).
    The ``face_transports`` divergence equals the step starts minus the step
    ends per cell of the eligible steps.

    Red on the pre-step rule ``== ALIVE`` (p0 and p5 not counted), on a
    rule without SETTLED (p2 not counted) or with it in every run, and on the
    post-hook set of earlier versions (p3, p5, p7 not counted)."""
    monkeypatch.setattr(Outcomes, "releases_settled", lambda self: lifts, raising=False)
    lat = [3.3 + 0.5 * i for i in range(8)]                # one grid row each
    section = {"grids": {"f": _FGRID}, "items": [
        {"name": "x", "type": "crossings", "by": ["line"], "lines": {"inline": [_LINE]},
         "log": True},
        {"name": "h", "type": "horizon_crossings", "depth": 20.0, "by": ["direction"],
         "log": True},
        {"name": "ft", "type": "face_transports", "grid": "f"}]}
    store = tmp_path / "x.zarr"
    z0 = [10.0, 10.0, 25.0] + [10.0] * 4 + [25.0]
    stats, init = hand(tmp_path, section, [4.1] * 8, lat, [0] * 8, modules=ALL_THREE,
                       three_d=True, z=z0, output_path=str(store))
    lon1 = [4.9, 4.1, 4.1, 4.9, 4.9, 4.9, 4.9, 4.9]
    z_s0 = [0.0, 10.0, 25.0, 10.0, 10.0, 0.0, 10.0, 25.0]
    z_s1 = [0.0, 10.0, 15.0, 10.0, 10.0, 0.0, 10.0, 0.0]
    drive_steps(stats, init, [
        {"lon": [4.1] * 8, "lat": lat, "z": z_s0,
         "status": [SURFACED, SETTLED, SETTLED, ALIVE, ALIVE, SURFACED, ALIVE, ALIVE]},
        {"lon": lon1, "lat": lat, "z": z_s1,
         "status": [SURFACED, SETTLED, ALIVE, RETIRED, OUTSIDE, SETTLED, ALIVE, SURFACED]},
    ])
    eligible = [0, 3, 5, 6, 7]
    assert int(_dense(stats, "x")["count"].sum()) == len(eligible)
    assert _dense(stats, "h")["count"].tolist() == [0, 1 + lifts]
    stats.commit(1)
    res = open_statistics(str(store))

    def rows(name, col):
        return np.concatenate([b[col] for b in res.rows(name)] or [np.zeros(0)]).tolist()
    assert sorted(rows("x", "particle")) == eligible
    up = [2, 7] if lifts else [7]
    assert rows("h", "particle") == up and rows("h", "direction") == [1] * len(up)
    ds = res.items["ft"]
    assert int(ds["east"].sum()) == len(eligible) and int(np.abs(ds["north"]).sum()) == 0
    div = analysis.face_divergence(res, "ft")["divergence"].values
    want = np.zeros((8, 8), dtype=np.int64)
    for p in eligible:
        j = int((lat[p] - 3.0) // 0.5)
        want[j, int((4.1 - 3.0) // 0.5)] += 1             # a start: a source
        want[j, int((lon1[p] - 3.0) // 0.5)] -= 1         # an end: a sink
    assert np.array_equal(div, want)


# ---------------------------------------------------------------------------
# sums
# ---------------------------------------------------------------------------

def test_sums_skip_module_statuses(tmp_path, sandbox):
    """A ``sums`` item of ``z`` and one of ``delta_z``: a particle that is
    SURFACED from step 0 on, SETTLED or RETIRED adds nothing (``n`` and the
    sums equal those of the same track without it); the ALIVE particle is
    summed in every step.

    Mutant: SURFACED added to the eligible statuses of ``sums`` (``n`` grows
    by the SURFACED steps): red."""
    section = {"grids": GRID, "items": [
        {"name": "z", "type": "sums", "by": ["cell"], "grid": "g", "quantities": ["z"]},
        {"name": "d", "type": "sums", "by": ["cell"], "grid": "g", "quantities": ["delta_z"]}]}

    def drive(directory, statuses, z):
        n = len(statuses[0])
        stats, init = hand(directory, section, [4.1] * n, [4.1] * n, [0] * n,
                           modules=ALL_THREE, three_d=True, z=z[0])
        drive_steps(stats, init, [{"lon": [4.1] * n, "lat": [4.1] * n, "z": z[k + 1],
                                   "status": statuses[k]} for k in range(len(statuses))])
        return {name: _dense(stats, name) for name in ("z", "d")}

    z_alive = [10.0, 12.0, 14.0, 16.0]
    z_other = [10.0, 0.0, 0.0, 0.0]
    with_others = drive(tmp_path / "w", [[ALIVE, SURFACED, SETTLED, RETIRED]] * 3,
                        [[z_alive[k], z_other[k], 30.0, 40.0] for k in range(4)])
    alone = drive(tmp_path / "a", [[ALIVE]] * 3, [[z_alive[k]] for k in range(4)])
    for name in ("z", "d"):
        assert set(with_others[name]) == set(alone[name])
        for key in alone[name]:
            assert np.array_equal(with_others[name][key], alone[name][key]), (name, key)
    assert int(with_others["z"]["n"].sum()) == 3


# ---------------------------------------------------------------------------
# without module statuses
# ---------------------------------------------------------------------------

def test_without_module_statuses_unchanged(tmp_path, sandbox):
    """Without modules and with modules that declare no status 6-8, with and
    without a maximum age: the coordinates, shapes and attributes of
    ``counts``, ``failures`` and ``snapshots`` (``per_particle``) are those
    of a run without modules (:data:`TRANSITIONS`, :data:`END_STATES`,
    :data:`POSITION_STATES` and their expiry forms; ``status`` a string).

    Red on the mutant that appends every module status to the label lists
    whatever is declared."""
    section = {"grids": GRID, "items": [
        _counts("c"), _counts("cb", "alive_and_beached"),
        {"name": "f", "type": "failures", "by": ["cell"], "grid": "g"},
        _snap("s", per_particle=True), _snap("sb", "alive_and_beached")]}
    for i, modules in enumerate((None, NO_MODULE_STATUS)):
        for max_age in (None, 2):
            stats, init = hand(tmp_path / f"{i}_{max_age}", section, [4.1] * 3, [4.1] * 3,
                               [0] * 3, modules=modules, max_age_steps=max_age)
            assert stats.declared == ()
            last = [ALIVE, BEACHED, EXPIRED if max_age else OUTSIDE]
            _seven(stats, init, last)
            e = max_age is not None
            assert stats.item("c").attrs()["status"] == "alive"
            assert stats.item("cb").attrs()["status"] == "alive_and_beached"
            assert stats.item("f").coords()["transition"].tolist() == [
                t[0] for t in (TRANSITIONS_EXPIRY if e else TRANSITIONS)]
            for name in ("s", "sb"):
                assert stats.item(name).coords()["end_state"].tolist() == list(
                    END_STATES_EXPIRY if e else END_STATES)
                assert _dense(stats, name)["ended"].shape == (1, 3 if e else 2)
            assert stats.item("s").attrs()["position_states"] == list(
                POSITION_STATES_EXPIRY if e else POSITION_STATES)
            assert stats.item("s").write_open_state()["state"].data[:, 0].tolist() == [
                1, 2, 4 if e else 3]
            assert stats.item("s").attrs()["status"] == "alive"
            assert _dense(stats, "s")["ended"].tolist() == [[1, 0, 1] if e else [1, 1]]
            assert _dense(stats, "sb")["ended"].tolist() == [[0, 0, 1] if e else [0, 1]]
            assert int(_dense(stats, "c")["count"].sum()) == 7        # 3 steps x 3, minus p1, p2 at step 2
            assert int(_dense(stats, "cb")["count"].sum()) == 8       # + p1 at step 2
