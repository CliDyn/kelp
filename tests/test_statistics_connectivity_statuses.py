"""``connectivity(kind='at_age')`` and ``positions_at_age`` next to module statuses.

The positions-table form of ``connectivity(kind='at_age')`` classifies every
particle of a ``snapshots`` positions table once, by the NAME of its code in
the item's ``position_states`` attribute and by the item's ``status`` set:

- ``count[source, destination]`` takes ``alive`` and every module status
  (``surfaced``, ``settled``, ``retired``) the status set names;
- ``ended[source, end_state]`` takes, in this order, ``beached`` (also when
  the set names it, as under ``alive_and_beached``), ``outside``, ``expired``
  (when ``position_states`` holds it) and every module status of
  ``position_states`` the set does not name;
- ``not_reached[source]`` takes ``not_reached``;

so ``count.sum("destination") + ended.sum("end_state") + not_reached`` is the
number of particles of each source.  The per-particle code of a status
depends on the store's labels (``surfaced`` is 4 without a maximum age and 5
with one), which is why the codes are read by name.  ``positions_at_age``
forwards the item's ``status`` attribute (``alive`` when the item has none);
``ftle`` keeps ``valid = (state == 1)``: code 1 is ``alive`` in every list.

The stores are written by sets driven by hand (``tests._status_stats.hand`` /
``drive_steps``) with states that hold the statuses 6-8.  Each test names in
its docstring the faulty implementation (mutant) that turns it red.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.statistics.items  # noqa: F401  (registers the item types)
from kelp.core.particles import ParticleStatus as S
from kelp.engine import registry
from kelp.statistics import open_statistics
from kelp.statistics.analysis import connectivity, ftle, positions_at_age
from tests._module_probe import Outcomes
from tests._status_stats import ALL_THREE, GRID, SURFACED_ONLY, drive_steps, hand

ALIVE, BEACHED, OUTSIDE = int(S.ALIVE), int(S.BEACHED), int(S.OUTSIDE)
EXPIRED, SURFACED, SETTLED, RETIRED = int(S.EXPIRED), int(S.SURFACED), int(S.SETTLED), int(S.RETIRED)
NOT_RELEASED = int(S.NOT_RELEASED)

#: The age of the tests: 3 steps of 1 h (reached at the end of global step 2).
AGE = 3 * 3600.0 / 86400.0
#: Source and destination boxes (lon0, lon1, lat0, lat1): the classification
#: adds ``none`` as the last entry.
BOXES = {"B0": [3.5, 4.5, 4.0, 6.0], "B1": [4.5, 5.5, 4.0, 6.0]}
LAT = 5.0
#: Never released within the three driven steps: ``not_reached``.
LATE = 5


@pytest.fixture
def sandbox(monkeypatch):
    """A registry with :class:`Outcomes` and no other runtime module."""
    monkeypatch.setattr(registry, "_RUNTIME_MODULES", {})
    registry.register_module(Outcomes)
    return monkeypatch


def _snap(status=None):
    item = {"name": "sn", "type": "snapshots", "by": ["cell"], "grid": "g",
            "ages_days": [AGE], "per_particle": True}
    if status is not None:
        item["status"] = status
    return item


def _store(tmp_path, particles, *, status=None, modules=None, expiry=False, extra=None):
    """Write a store of one ``snapshots`` item ``sn`` (``per_particle``) and open it.

    ``particles`` is a list of ``(release_lon, lon_at_age, status_at_age)``;
    a status ``None`` is a particle released at step :data:`LATE` (never
    reached).  Steps 0 and 1 keep every released particle ALIVE at its
    release position; step 2 (age 3 steps) puts each in its status at its
    position at the age.
    """
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = tmp_path / "s.zarr"
    section = {"grids": GRID, "items": [_snap(status)]}
    if extra:
        section.update(extra)
    lon0 = [p[0] for p in particles]
    rel = [LATE if p[2] is None else 0 for p in particles]
    n = len(particles)
    stats, init = hand(tmp_path, section, lon0, [LAT] * n, rel, modules=modules,
                       max_age_steps=(2 if expiry else None), output_path=str(store))
    before = [NOT_RELEASED if p[2] is None else ALIVE for p in particles]
    at_age = [NOT_RELEASED if p[2] is None else p[2] for p in particles]
    drive_steps(stats, init, [
        {"lon": lon0, "lat": [LAT] * n, "status": before},
        {"lon": lon0, "lat": [LAT] * n, "status": before},
        {"lon": [p[1] for p in particles], "lat": [LAT] * n, "status": at_age},
    ])
    stats.commit(2)
    return open_statistics(str(store))


def _conn(res):
    return connectivity(res, "sn", kind="at_age", age_days=AGE, sources=BOXES,
                        destinations=BOXES)


def _row_sums(out):
    return (out["count"].sum("destination") + out["ended"].sum("end_state")
            + out["not_reached"]).values.tolist()


def _module_particles(expiry):
    """Eleven particles (ten without a maximum age) over the sources B0, B1 and
    none: B0 holds ALIVE (to B1), BEACHED, OUTSIDE, [EXPIRED] and one not
    reached; B1 holds ALIVE (to B0), SURFACED (in B1), SETTLED (to none),
    RETIRED and one not reached; ``none`` (6.2 E) holds one SURFACED particle
    that ends in B0."""
    ps = [(4.0, 5.0, ALIVE), (4.1, 4.1, BEACHED), (4.2, 4.2, OUTSIDE)]
    if expiry:
        ps.append((4.3, 4.3, EXPIRED))
    ps += [(4.4, 4.4, None),
           (5.0, 4.0, ALIVE), (5.1, 5.1, SURFACED), (5.2, 6.2, SETTLED), (5.3, 5.3, RETIRED),
           (5.4, 5.4, None),
           (6.2, 4.2, SURFACED)]
    return ps


@pytest.mark.parametrize("expiry", [False, True], ids=["no_expiry", "expiry"])
def test_partition_alive_and_beached(tmp_path, sandbox, expiry):
    """``status: alive_and_beached`` with SURFACED, SETTLED and RETIRED declared:
    ``count`` holds only the ALIVE particles; ``ended`` is ``beached outside
    [expired] surfaced settled retired`` with each status in its own column
    (BEACHED there although the set names it); every source's row sum is its
    number of particles.  The per-particle code of ``surfaced`` is 4 without a
    maximum age and 5 with one.

    Red on the source that partitions by the fixed codes 1 / 2 / 3 / 4 (the
    codes 4-7 of the module statuses fall in no bucket or in ``expired``: the
    ``end_state`` coordinate stops at ``outside`` / ``expired``, the row sums
    break) and on the mutant that reads ``surfaced`` as code 5 in both layouts
    (without a maximum age 5 is ``settled``: the ``surfaced`` and ``settled``
    columns change)."""
    res = _store(tmp_path, _module_particles(expiry), status="alive_and_beached",
                 modules=ALL_THREE, expiry=expiry)
    states = res.items["sn"].attrs["position_states"]
    assert states.index("surfaced") == (5 if expiry else 4)
    out = _conn(res)
    exp_col = ["expired"] if expiry else []
    assert out.coords["end_state"].values.tolist() == (
        ["beached", "outside"] + exp_col + ["surfaced", "settled", "retired"])
    assert out.coords["source"].values.tolist() == ["B0", "B1", "none"]
    np.testing.assert_array_equal(out["count"].values, [[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    e = [1] if expiry else []
    z = [0] if expiry else []
    np.testing.assert_array_equal(out["ended"].values, [
        [1, 1] + e + [0, 0, 0],
        [0, 0] + z + [1, 1, 1],
        [0, 0] + z + [1, 0, 0]])
    np.testing.assert_array_equal(out["not_reached"].values, [1, 1, 0])
    assert _row_sums(out) == [5 if expiry else 4, 5, 1]
    assert int(out["count"].sum() + out["ended"].sum() + out["not_reached"].sum()) == (
        11 if expiry else 10)


@pytest.mark.parametrize("expiry", [False, True], ids=["no_expiry", "expiry"])
def test_partition_named_module_status(tmp_path, sandbox, expiry):
    """``status: [alive, surfaced]``: the SURFACED particles are in ``count``
    by their destination (B1 -> B1, none -> B0), ``ended`` is ``beached
    outside [expired] settled retired`` (no ``surfaced`` column) with SETTLED
    and RETIRED (and EXPIRED) in their columns; row sums as before.

    Red on the mutant that leaves a named module status in ``ended`` (the
    ``surfaced`` column comes back, ``count`` loses 2) and on the one that
    takes the code of ``surfaced`` from one layout only (4 or 5: in the other
    layout SURFACED is counted as SETTLED or EXPIRED and a settled or expired
    particle is counted as reaching a destination)."""
    res = _store(tmp_path, _module_particles(expiry), status=["alive", "surfaced"],
                 modules=ALL_THREE, expiry=expiry)
    out = _conn(res)
    exp_col = ["expired"] if expiry else []
    assert out.coords["end_state"].values.tolist() == (
        ["beached", "outside"] + exp_col + ["settled", "retired"])
    np.testing.assert_array_equal(out["count"].values, [[0, 1, 0], [1, 1, 0], [1, 0, 0]])
    e = [1] if expiry else []
    z = [0] if expiry else []
    np.testing.assert_array_equal(out["ended"].values, [
        [1, 1] + e + [0, 0],
        [0, 0] + z + [1, 1],
        [0, 0] + z + [0, 0]])
    np.testing.assert_array_equal(out["not_reached"].values, [1, 1, 0])
    assert _row_sums(out) == [5 if expiry else 4, 5, 1]


def test_partition_with_surfaced_alone(tmp_path, sandbox):
    """Only SURFACED declared, ``status: alive``: ``position_states`` ends at
    ``surfaced`` (code 4), ``ended`` is ``beached outside surfaced``; a list
    of three module statuses in the set's ``ended`` is not assumed.

    Red on the source that partitions by the fixed codes 1 / 2 / 3 (code 4 in
    no bucket: the row sum of B1 is 1, not 2)."""
    ps = [(4.0, 4.0, ALIVE), (4.1, 4.1, BEACHED), (5.0, 5.0, SURFACED), (5.1, 5.1, ALIVE)]
    res = _store(tmp_path, ps, modules=SURFACED_ONLY)
    out = _conn(res)
    assert out.coords["end_state"].values.tolist() == ["beached", "outside", "surfaced"]
    np.testing.assert_array_equal(out["count"].values, [[1, 0, 0], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(out["ended"].values, [[1, 0, 0], [0, 0, 1], [0, 0, 0]])
    assert _row_sums(out) == [2, 2, 0]


_RULE_1_3_1 = {
    # (expiry, status) -> (end_state, count, ended, not_reached), written from the rule of
    # earlier versions: code 1 into count, 2 and 3 (and 4 with a maximum age) into ended,
    # 0 into not_reached; BEACHED in ended also under alive_and_beached.
    (False, "alive"): (["beached", "outside"], [[1, 0, 0], [0, 1, 0], [0, 0, 0]],
                       [[1, 0], [0, 1], [0, 0]], [1, 0, 0]),
    (False, "alive_and_beached"): (["beached", "outside"], [[1, 0, 0], [0, 1, 0], [0, 0, 0]],
                                   [[1, 0], [0, 1], [0, 0]], [1, 0, 0]),
    (True, "alive"): (["beached", "outside", "expired"], [[1, 0, 0], [0, 1, 0], [0, 0, 0]],
                      [[1, 0, 0], [0, 1, 1], [0, 0, 0]], [1, 0, 0]),
    (True, "alive_and_beached"): (["beached", "outside", "expired"],
                                  [[1, 0, 0], [0, 1, 0], [0, 0, 0]],
                                  [[1, 0, 0], [0, 1, 1], [0, 0, 0]], [1, 0, 0]),
}


@pytest.mark.parametrize("expiry", [False, True], ids=["no_expiry", "expiry"])
@pytest.mark.parametrize("status", ["alive", "alive_and_beached"])
@pytest.mark.parametrize("modules", [None, {"outcomes": {}}], ids=["no_modules", "no_status"])
def test_1_3_1_store_unchanged(tmp_path, sandbox, expiry, status, modules):
    """A store without module statuses (no ``modules`` section, or modules
    that declare none), with and without a maximum age, ``status: alive`` and
    ``alive_and_beached``: the arrays and coordinates are those of the rule of
    earlier versions (:data:`_RULE_1_3_1`), the ``status`` attribute is the
    string.

    Red on the mutant that counts BEACHED under ``alive_and_beached`` (the
    ``count`` of B0 gains 1 and its ``beached`` column loses it)."""
    ps = [(4.0, 4.0, ALIVE), (4.1, 4.1, BEACHED), (4.2, 4.2, None),
          (5.0, 5.0, ALIVE), (5.1, 5.1, OUTSIDE)]
    if expiry:
        ps.append((5.2, 5.2, EXPIRED))
    res = _store(tmp_path, ps, status=status, modules=modules, expiry=expiry)
    assert res.items["sn"].attrs["status"] == status
    out = _conn(res)
    end_state, count, ended, not_reached = _RULE_1_3_1[(expiry, status)]
    assert out.coords["end_state"].values.tolist() == end_state
    assert out.coords["source"].values.tolist() == ["B0", "B1", "none"]
    assert out.coords["destination"].values.tolist() == ["B0", "B1", "none"]
    np.testing.assert_array_equal(out["count"].values, count)
    np.testing.assert_array_equal(out["ended"].values, ended)
    np.testing.assert_array_equal(out["not_reached"].values, not_reached)
    for name in ("count", "ended", "not_reached"):
        assert out[name].dtype == np.int64
    assert dict(out.attrs) == {"kind": "at_age", "age_days": AGE,
                               "denominator": "source_count"}


def test_status_forwarded(tmp_path, sandbox):
    """``positions_at_age(...).attrs["status"]`` is the item's ``status``
    attribute: the list of names for ``[alive, surfaced]``, the string for
    ``alive_and_beached``; an item without the attribute (a store of an
    earlier version) reads as ``alive``, and ``connectivity`` then counts
    ALIVE alone.

    Red on the source that does not forward the attribute (KeyError) and on
    the mutant whose default is ``alive_and_beached``."""
    ps = [(4.0, 4.0, ALIVE), (5.0, 5.0, SURFACED)]
    res = _store(tmp_path / "l", ps, status=["alive", "surfaced"], modules=SURFACED_ONLY)
    pos = positions_at_age(res, "sn", AGE)
    assert list(pos.attrs["status"]) == ["alive", "surfaced"]
    assert pos.attrs["position_states"] == ["not_reached", "alive", "beached", "outside",
                                            "surfaced"]
    np.testing.assert_array_equal(_conn(res)["count"].values, [[1, 0, 0], [0, 1, 0], [0, 0, 0]])

    res = _store(tmp_path / "b", [(4.0, 4.0, ALIVE), (4.1, 4.1, BEACHED)],
                 status="alive_and_beached")
    assert positions_at_age(res, "sn", AGE).attrs["status"] == "alive_and_beached"

    res = _store(tmp_path / "m", ps, status=["alive", "surfaced"], modules=SURFACED_ONLY)
    del res.items["sn"].attrs["status"]
    assert positions_at_age(res, "sn", AGE).attrs["status"] == "alive"
    out = _conn(res)
    np.testing.assert_array_equal(out["count"].values, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])
    assert out.coords["end_state"].values.tolist() == ["beached", "outside", "surfaced"]
    np.testing.assert_array_equal(out["ended"].values, [[0, 0, 0], [0, 0, 1], [0, 0, 0]])


def test_unknown_state_refused(tmp_path, sandbox):
    """A ``position_states`` attribute with a name the function does not know
    is refused with a ``ValueError`` naming the store, the item and the name.

    Red on the source that partitions by the fixed codes (no refusal: the
    unknown code is dropped and the row sum breaks silently)."""
    res = _store(tmp_path, [(4.0, 4.0, ALIVE), (5.0, 5.0, SURFACED)], modules=SURFACED_ONLY)
    res.items["sn"].attrs["position_states"] = ["not_reached", "alive", "beached", "outside",
                                                "floating"]
    with pytest.raises(ValueError) as err:
        _conn(res)
    msg = str(err.value)
    assert str(res.path) in msg
    assert "'sn'" in msg
    assert "'floating'" in msg
    assert "connectivity(kind='at_age')" in msg


def _lattice(tmp_path, centre_status, modules, status=None):
    """A 3 x 3 release lattice (``seed_grid``), stretched by 2 in longitude
    around 5 E at the age; the centre particle in ``centre_status``; the
    snapshots item's ``status`` option is ``status`` (default ``alive``)."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    store = tmp_path / "s.zarr"
    lon_r, lat_r = np.meshgrid([4.5, 5.0, 5.5], [4.5, 5.0, 5.5])
    lon0, lat0 = lon_r.ravel(), lat_r.ravel()
    lon1 = 5.0 + 2.0 * (lon0 - 5.0)
    section = {"grids": GRID, "seed_grid": {"shape": [3, 3]}, "items": [_snap(status)]}
    stats, init = hand(tmp_path, section, lon0, lat0, [0] * 9, modules=modules,
                       output_path=str(store))
    at_age = [ALIVE] * 9
    at_age[4] = centre_status
    drive_steps(stats, init, [
        {"lon": lon0, "lat": lat0, "status": [ALIVE] * 9},
        {"lon": lon0, "lat": lat0, "status": [ALIVE] * 9},
        {"lon": lon1, "lat": lat0, "status": at_age},
    ])
    stats.commit(2)
    return open_statistics(str(store))


def test_ftle_valid_is_alive(tmp_path, sandbox):
    """``ftle`` on a lattice whose centre particle is SURFACED at the age:
    the centre node is left out of the valid set (NaN there), as a BEACHED
    one, also when the item's ``status`` names ``surfaced``; with the centre
    ALIVE the node is finite.

    Red on the mutant that takes every reached particle as valid (``state !=
    0`` or the codes of the ``count`` bucket): the centre node is finite."""
    alive = ftle(_lattice(tmp_path / "a", ALIVE, SURFACED_ONLY), "sn", AGE)
    assert np.isfinite(alive.values[0, 1, 1])
    surfaced = ftle(_lattice(tmp_path / "s", SURFACED, SURFACED_ONLY,
                             status=["alive", "surfaced"]), "sn", AGE)
    assert np.isnan(surfaced.values[0, 1, 1])
    beached = ftle(_lattice(tmp_path / "b", BEACHED, SURFACED_ONLY), "sn", AGE)
    np.testing.assert_array_equal(np.isnan(surfaced.values), np.isnan(beached.values))
    np.testing.assert_array_equal(surfaced.values, beached.values)
