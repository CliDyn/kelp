"""Icebergs at a coast and at the front of an ice shelf (``kelp.engine.coast``), and beside the
beaching model.

The mesh is a box of 5 x 5 nodes (0..4 degrees, 32 triangles).  Its twin has an ice shelf over
the two eastern columns of cells: the elements with 2 < lon < 4 start at a deeper level
(``elem_ulevels`` 2) and so do the nodes with lon 3 and 4 (``node_first_layer`` 1); a node on the
shelf front (lon 2) belongs to open water.  An element of the column next to the front therefore
has open nodes.

Each test names in its docstring the change of the source (mutant) that turns it red.
"""
from __future__ import annotations

import numpy as np
import pytest

import kelp.tracking as tracking
from kelp.core.io import VelocityField
from kelp.core.particles import ParticleStatus as S
from kelp.core.particles import StatusReason as R
from kelp.core.particles import make_state
from kelp.engine import coast
from kelp.engine.coast import hold_at_coast, shelf_elements
from kelp.numerics.integrators import euler_step
from tests import _gen_golden_stores as gs
from tests.test_live_statuses import _hook, _state, _statuses, _vel

BERG = (int(S.SURFACED), int(R.ICEBERG))
#: the metadata an ice shelf is known by
SOURCES = ("elem_ulevels", "node_first_layer")


def _box(*sources):
    """The box; with ``sources`` the ice shelf in these metadata arrays."""
    mesh = gs._mesh(depth=50.0)
    shelf = {"elem_ulevels": np.where(mesh.elem_center_lon > 2.0, 2, 1).astype(np.int32),
             "node_first_layer": (mesh.nodes_lon > 2.5).astype(np.int32)}
    mesh.metadata = {**(mesh.metadata or {}), **{name: shelf[name] for name in sources}}
    return mesh


def _step(mesh, start, end, *, failed=False, pair=BERG, first=False, why=R.OUT_OF_BOUNDS):
    """``(before, after, state, held)`` of one particle that began the step at ``start`` with the
    status and reason ``pair`` and no known nearest node.  A failed step is ``OUTSIDE`` at
    ``start`` (the step function puts it back), any other one ends at ``end``."""
    before = make_state([start[0]], [start[1]])
    before = before.replace(status=np.array([pair[0]], np.int32),
                            failure_reason=np.array([pair[1]], np.int8))
    after = before.replace(lon=np.array([end[0]]), lat=np.array([end[1]]), z=np.array([-0.0]),
                           u=np.array([0.25]), v=np.array([-0.5]))
    if failed:
        after = after.replace(lon=before.lon.copy(), lat=before.lat.copy(),
                              status=np.array([S.OUTSIDE], np.int32),
                              failure_reason=np.array([why], np.int8))
    state, held = hold_at_coast(before, after, before.status, before.failure_reason, mesh,
                                shelf=shelf_elements(mesh), first=np.array([first]))
    assert held.dtype == np.uint8 and held.shape == (1,)
    return before, after, state, int(held[0])


def _pair(state):
    return int(state.status[0]), int(state.failure_reason[0])


def _at(state):
    return float(state.lon[0]), float(state.lat[0])


def test_shelf_elements():
    """Both metadata arrays give the two eastern columns (16 of 32 elements), also with a vertex
    padded by -1; None without the metadata and when no element lies under a shelf.

    Mutant: the padding read as the last node (which lies under the shelf) -> red (32)."""
    east = _box().elem_center_lon > 2.0
    assert int(east.sum()) == 16
    for sources in (("elem_ulevels",), ("node_first_layer",), SOURCES):
        np.testing.assert_array_equal(shelf_elements(_box(*sources)), east)
    padded = _box("node_first_layer")
    padded.elem_nodes = np.column_stack([padded.elem_nodes, np.full(32, -1, np.int32)])
    np.testing.assert_array_equal(shelf_elements(padded), east)
    assert shelf_elements(_box()) is None
    none = _box(*SOURCES)
    none.metadata.update(elem_ulevels=np.ones(32, np.int32), node_first_layer=np.zeros(25, int))
    assert shelf_elements(none) is None


@pytest.mark.parametrize("why", [R.INTERPOLATION_FAILED, R.OUT_OF_BOUNDS])
def test_failed_step_is_held(why):
    """An iceberg whose step failed is back at its start: the position, the depth +0.0, the pair
    (6, 12), the nearest node of the start although the state knew none (-1), ``held`` 1; the
    velocity it was pushed with is kept.  ``after`` itself is not changed.

    Mutant: the nearest node taken from ``before`` -> red (-1)."""
    mesh = _box()
    _before, after, state, held = _step(mesh, (3.6, 1.7), (3.6, 1.7), failed=True, why=why)
    assert held == 1 and _pair(state) == BERG and _at(state) == (3.6, 1.7)
    assert state.z[0] == 0.0 and not np.signbit(state.z[0])
    node = int(state.nearest_node[0])
    assert (mesh.nodes_lon[node], mesh.nodes_lat[node]) == (4.0, 2.0)
    assert (state.u[0], state.v[0]) == (0.25, -0.5)
    assert _pair(after) == (int(S.OUTSIDE), int(why)) and after.nearest_node[0] == -1


def test_held_after_the_real_step_function():
    """Euler steps of a day at 1 m/s eastward (0.78 degrees), seven of them: an iceberg from
    (1.5, 1.5) moves in the first three, then stands still in the last element before the edge,
    ``held`` in each step; an iceberg seeded outside the box is ``OUTSIDE`` from the first step
    on, a surfaced passive particle beside the first iceberg from the fourth.

    Mutant: the failed step not looked for -> red (the iceberg is ``OUTSIDE``)."""
    mesh = _box()
    ones = np.ones(mesh.n_elements)
    vel = VelocityField(u=ones, v=0.0 * ones, eta=np.zeros(mesh.n_nodes))
    state = make_state([1.5, 5.0, 1.5], [1.5, 1.5, 1.5])
    state = state.replace(status=np.full(3, S.SURFACED, np.int32),
                          failure_reason=np.array([R.ICEBERG, R.ICEBERG, R.SURFACE_HIT], np.int8))
    lons, helds = [], []
    for g in range(7):
        before = state
        after = tracking._step_mobile(euler_step, state, vel, mesh, 86400.0, 1.0, layer=0)
        state, held = hold_at_coast(before, after, before.status, before.failure_reason, mesh,
                                    shelf=None, first=np.full(3, g == 0))
        lons.append(float(state.lon[0]))
        helds.append(held.tolist())
    assert helds == [[0, 0, 0]] * 3 + [[1, 0, 0]] * 4
    assert 1.5 < lons[0] < lons[1] < lons[2] < 4.0 and set(lons[3:]) == {lons[2]}
    assert _statuses(state) == [S.SURFACED, S.OUTSIDE, S.OUTSIDE]
    assert int(state.failure_reason[0]) == int(R.ICEBERG)
    assert state.lon[2] == lons[2]


@pytest.mark.parametrize("why", [R.INTERPOLATION_FAILED, R.OUT_OF_BOUNDS])
@pytest.mark.parametrize("sources", [(), SOURCES], ids=["no shelf", "shelf"])
def test_seed_on_land_goes_out(sources, why):
    """An iceberg that starts in no element stays ``OUTSIDE`` with the reason of its failure, in
    its first step and in a later one, also beside a node under the shelf.

    Mutant: the hold without the test of the start element -> red (held)."""
    mesh = _box(*sources)
    for first in (True, False):
        _b, after, state, held = _step(mesh, (4.6, 2.1), (4.6, 2.1), failed=True, first=first,
                                       why=why)
        assert held == 0 and state is after and _pair(state) == (int(S.OUTSIDE), int(why))


@pytest.mark.parametrize("sources", [("elem_ulevels",), ("node_first_layer",)],
                         ids=lambda s: s[0])
def test_start_under_shelf_goes_out(sources):
    """An iceberg released under the shelf is ``OUTSIDE`` / ``OUT_OF_BOUNDS`` at its release
    position after its first step, wherever that step ended; if the step failed it keeps the
    reason of the failure.  In a later step it is never held.

    Mutant: no test of the start -> red (held at the start)."""
    mesh = _box(*sources)
    start = (2.3, 1.2)
    for end in ((3.5, 1.2), (1.5, 1.2)):                # further in, and out of the cavity
        _b, _a, state, held = _step(mesh, start, end, first=True)
        assert held == 0 and _at(state) == start
        assert _pair(state) == (int(S.OUTSIDE), int(R.OUT_OF_BOUNDS))
        node = int(state.nearest_node[0])
        assert (mesh.nodes_lon[node], mesh.nodes_lat[node]) == (2.0, 1.0)
    _b, after, state, held = _step(mesh, start, start, first=True, failed=True,
                                   why=R.INTERPOLATION_FAILED)
    assert held == 0 and state is after
    for kw in (dict(), dict(failed=True)):
        _b, after, state, held = _step(mesh, start, (3.5, 1.2), first=False, **kw)
        assert held == 0 and state is after, kw


@pytest.mark.parametrize("sources, end", [
    (("elem_ulevels",), (3.2, 1.6)), (("node_first_layer",), (3.2, 1.6)),
    (("elem_ulevels",), (2.2, 2.1)), (("node_first_layer",), (2.2, 2.1)), (SOURCES, (2.2, 2.1)),
], ids=["elem_ulevels", "node_first_layer", "front element, elem_ulevels",
        "front element, node_first_layer", "front element, both"])
def test_arrival_under_shelf_is_held(sources, end):
    """An iceberg from open water that ends its step under the shelf is back at its start,
    ``held`` 1; in the front column too, where the nearest node is one of open water.  A step
    that ends in open water is not changed (``after`` itself).

    Mutant: the shelf found by the nearest node alone -> red (front element, not held)."""
    mesh = _box(*sources)
    for first in (True, False):
        _b, _a, state, held = _step(mesh, (1.5, 1.4), end, first=first)
        assert held == 1 and _pair(state) == BERG and _at(state) == (1.5, 1.4)
        assert state.nearest_node[0] >= 0 and state.u[0] == 0.25
        _b, after, state, held = _step(mesh, (1.5, 1.4), (1.8, 1.1), first=first)
        assert held == 0 and state is after


@pytest.mark.parametrize("pair", [(S.SURFACED, R.SURFACE_HIT), (S.SURFACED, R.FROZEN_IN),
                                  (S.ALIVE, R.NONE), (S.ALIVE, R.ICEBERG)])
def test_other_surfaced_not_held(pair):
    """Only the pair (``SURFACED``, ``ICEBERG``) is held: for a surfaced particle with another
    reason and for an alive one ``after`` is returned as it is, after a failed step, an arrival
    under the shelf and a release there.

    Mutant: the reason not tested -> red (``SURFACED`` with the reasons 3 and 11 held)."""
    mesh = _box(*SOURCES)
    for start, kw in (((1.5, 1.4), dict(failed=True)), ((1.5, 1.4), {}),
                      ((3.5, 1.2), dict(first=True))):
        _b, after, state, held = _step(mesh, start, (3.2, 1.6), pair=pair, **kw)
        assert held == 0 and state is after, (start, kw)


def test_no_shelf_no_search(monkeypatch):
    """Without a shelf no element is searched in a step in which no iceberg failed; one failed
    iceberg among three costs a search for one position.

    Mutant: the start of every iceberg located -> red."""
    sizes = []
    real = coast.find_containing_elements

    def spy(mesh, lons, lats, nodes):
        sizes.append(len(lons))
        return real(mesh, lons, lats, nodes)

    monkeypatch.setattr(coast, "find_containing_elements", spy)
    mesh = _box()
    before = _state(mesh, [1.5, 2.5, 3.6], [1.4] * 3, [S.SURFACED] * 3, reasons=[R.ICEBERG] * 3)
    first = np.ones(3, bool)
    state, held = hold_at_coast(before, before, before.status, before.failure_reason, mesh,
                                shelf=None, first=first)
    assert state is before and held.tolist() == [0, 0, 0] and sizes == []
    after = before.replace(status=np.array([S.SURFACED, S.SURFACED, S.OUTSIDE], np.int32))
    state, held = hold_at_coast(before, after, before.status, before.failure_reason, mesh,
                                shelf=None, first=first)
    assert held.tolist() == [0, 0, 1] and sizes == [1]


# ---------------------------------------------------------------------------
# beside the beaching model
# ---------------------------------------------------------------------------

def test_on_failure_leaves_icebergs(monkeypatch):
    """Failed steps beside a shallow coast (0.5 m, inside the 0.6 m zone) with ``on_failure``: a
    particle that was an iceberg at the step start stays ``OUTSIDE`` with its reason; a
    frozen-in, a surfaced and an alive one become ``BEACHED`` with the reason 0 as before.
    Without ``prev_reason`` all four become ``BEACHED``.

    Mutants: ``prev_reason`` not used -> red (the iceberg beaches); ``coastal_set`` used for the
    failed particles too -> red (the frozen-in one stays ``OUTSIDE``)."""
    mesh = gs._mesh(depth=0.5)
    st = _state(mesh, [2.0] * 4, [2.1] * 4, [S.OUTSIDE] * 4, reasons=[R.OUT_OF_BOUNDS] * 4)
    prev = np.array([S.SURFACED, S.SURFACED, S.SURFACED, S.ALIVE], dtype=np.int32)
    out = _hook(st, prev, mesh, _vel(mesh), ["on_failure"])
    assert _statuses(out) == [S.BEACHED] * 4

    real = tracking._apply_beaching_hook
    prev_reason = np.array([R.ICEBERG, R.FROZEN_IN, R.SURFACE_HIT, R.NONE], dtype=np.int8)
    monkeypatch.setattr(tracking, "_apply_beaching_hook",
                        lambda *a: real(*a, prev_reason=prev_reason))
    out = _hook(st, prev, mesh, _vel(mesh), ["on_failure"])
    assert _statuses(out) == [S.OUTSIDE, S.BEACHED, S.BEACHED, S.BEACHED]
    assert out.failure_reason.tolist() == [int(R.OUT_OF_BOUNDS), 0, 0, 0]


def test_criteria_skip_icebergs():
    """On a dry node in an element at the edge the criteria ``depth``, ``coastal_element`` and
    ``stochastic`` (with certainty) beach a surfaced particle and never an iceberg, which keeps
    its status and reason.

    Mutant: ``ICEBERG`` not left out of ``coastal_set`` -> red (beached by each criterion)."""
    mesh = gs._mesh(depth=0.1)
    st = _state(mesh, [0.2] * 2, [0.2] * 2, [S.SURFACED] * 2, reasons=[R.ICEBERG, R.SURFACE_HIT])
    for crit, kw in ((["depth"], {}), (["coastal_element"], {}), (["stochastic"], {"t_beach": 1.0}),
                     (["depth", "coastal_element", "stochastic", "on_failure"], {"t_beach": 1.0})):
        out = _hook(st, st.status, mesh, _vel(mesh), crit, **kw)
        assert _statuses(out) == [S.SURFACED, S.BEACHED], crit
        assert out.failure_reason.tolist() == [int(R.ICEBERG), 0], crit
