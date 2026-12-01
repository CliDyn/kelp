"""Tests of ``kelp.statistics.lines``: polylines (GeoJSON and inline), densifying,
the spatial hash of the pieces, the crossing rule of a step against a piece and
the horizon rule.

Unless a test says otherwise the line is one meridional piece at lon 5.0 from
lat 4 to lat 6 (``max_piece_km=1000``, so a piece is an original edge), every
particle is eligible, and the coordinates are exactly representable, so the
``frac`` values are exact.
"""
import dataclasses
import json
import math

import numpy as np
import pytest

from kelp.statistics import lines as L
from kelp.statistics.grids import wrap180


def _line(name, coords, depth_range=None, segment_ids=None):
    return {"name": name, "coords": np.asarray(coords, dtype=np.float64),
            "depth_range": depth_range,
            "segment_ids": None if segment_ids is None else np.asarray(segment_ids, np.int32)}


MERID = _line("m", [(5.0, 4.0), (5.0, 6.0)])


def _set(*lines, max_piece_km=1000.0, **kw):
    return L.build_line_set(list(lines), max_piece_km=max_piece_km, **kw)


def _cross(ls, steps, z0=None, z1=None, eligible=None):
    a = np.asarray(steps, dtype=np.float64).reshape(-1, 4)
    n = a.shape[0]
    z0 = np.zeros(n) if z0 is None else np.asarray(z0, dtype=np.float64)
    z1 = np.zeros(n) if z1 is None else np.asarray(z1, dtype=np.float64)
    eligible = np.ones(n, dtype=bool) if eligible is None else np.asarray(eligible, dtype=bool)
    return L.find_crossings(ls, a[:, 0], a[:, 1], z0, a[:, 2], a[:, 3], z1, eligible)


_EVENT_FIELDS = ("particle", "piece", "frac", "step_direction", "lon", "lat", "z", "ordinal")
_EVENT_DTYPES = {"particle": np.int64, "piece": np.int32, "frac": np.float64,
                 "step_direction": np.int8, "lon": np.float64, "lat": np.float64,
                 "z": np.float64, "ordinal": np.int32}


def _assert_events_equal(a, b):
    for f in _EVENT_FIELDS:
        x, y = getattr(a, f), getattr(b, f)
        assert x.dtype == y.dtype, f
        assert np.array_equal(x, y), (f, x, y)


def _cells(ls):
    """(row, lon cell) of every hash registration, per piece."""
    h = ls._hash
    out = {}
    for c in range(h.keys.size):
        for t in range(h.starts[c], h.starts[c + 1]):
            out.setdefault(int(h.pieces[t]), set()).add(divmod(int(h.keys[c]), h.n_lon))
    return out


# ---------------------------------------------------------------------------
# The crossing rule
# ---------------------------------------------------------------------------

def test_simple_crossing_both_directions():
    ls = _set(MERID)
    ev = _cross(ls, [(4.75, 5.0, 5.25, 5.0)])
    assert ev.particle.tolist() == [0] and ev.piece.tolist() == [0]
    assert ev.frac.tolist() == [0.5] and ev.ordinal.tolist() == [0]
    assert ev.lon.tolist() == [5.0] and ev.lat.tolist() == [5.0] and ev.z.tolist() == [0.0]
    # west of a northward line is its + side: the eastward step goes + -> -
    assert ev.step_direction.tolist() == [1]
    for f, dt in _EVENT_DTYPES.items():
        assert getattr(ev, f).dtype == dt, f
    ev = _cross(ls, [(5.25, 5.0, 4.75, 5.0)])
    assert ev.frac.tolist() == [0.5] and ev.step_direction.tolist() == [0]


def test_crossing_lon_convention():
    base = _cross(_set(MERID), [(4.75, 5.0, 5.25, 5.0)])
    for line_lon in (5.0, -355.0, 365.0):
        ls = _set(_line("m", [(line_lon, 4.0), (line_lon, 6.0)]))
        for shift in (0.0, 360.0, -360.0):
            ev = _cross(ls, [(4.75 + shift, 5.0, 5.25 + shift, 5.0)])
            _assert_events_equal(ev, base)


def test_crossing_in_neighbouring_hash_cell():
    ls = _set(_line("m", [(5.0625, 4.0), (5.0625, 6.0)]), hash_cell_deg=0.125)
    assert ls._hash.n_lon == 2880
    assert {i for _, i in _cells(ls)[0]} == {40}            # registered in lon cell 40 only
    # from cell 39 eastward, and from cell 41 westward
    for step in [(4.96875, 5.03125, 5.09375, 5.03125), (5.15625, 5.03125, 5.03125, 5.03125)]:
        assert math.floor(step[0] / 0.125) != 40
        ev = _cross(ls, [step])
        assert ev.piece.tolist() == [0] and ev.frac.tolist() == [0.75]


def test_antimeridian_crossing():
    # Red when every longitude difference is left unwrapped (M4d, dlon included).
    # The chart-only form (u0, ud, ub unwrapped, dlon wrapped) leaves this test
    # green -- the lift puts the end back by a whole turn -- and is caught by
    # test_crossing_lon_convention.
    ls = _set(_line("a", [(180.0, -1.0), (180.0, 1.0)]))
    ev = _cross(ls, [(179.75, 0.0, -179.75, 0.0)])
    assert ev.piece.tolist() == [0] and ev.frac.tolist() == [0.5]
    assert ev.lon.tolist() == [-180.0] and ev.lat.tolist() == [0.0]
    ev = _cross(ls, [(-179.75, 0.0, 179.75, 0.0)])
    assert ev.frac.tolist() == [0.5] and ev.lon.tolist() == [-180.0]


def test_step_across_the_branch_opposite_a_piece():
    ls = _set(_line("p", [(0.0, 0.0), (0.0, 1.0)]), hash_cell_deg=0.125)
    assert any(i == 0 for _, i in _cells(ls)[0])          # the step starts in a cell of the piece
    assert wrap180(180.015625 - 0.03125) == 179.984375
    ev = _cross(ls, [(0.03125, 0.5, 180.015625, 0.5)])
    assert ev.particle.size == 0
    ev = _cross(ls, [(0.03125, 0.5, -0.03125, 0.5)])
    assert ev.piece.tolist() == [0] and ev.frac.tolist() == [0.5]


@pytest.mark.parametrize("cell", [None, 0.125])
def test_crossing_in_an_adjacent_piece_image(cell):
    ls = _set(_line("n", [(0.0, 89.0), (0.25, 89.5)]), hash_cell_deg=cell)
    assert ls.n_pieces == 1
    assert wrap180(0.09375 - (-179.9375)) == -179.96875
    ev = _cross(ls, [(-179.9375, 89.25, 0.09375, 89.25)])
    assert ev.piece.tolist() == [0]
    assert 0.9998 < ev.frac[0] < 0.9999
    assert abs(ev.lon[0] - 0.125) < 1e-9
    assert ev.lat[0] == 89.25                     # s = (89.25 - 89.0) / 0.5 = 0.5
    back = _cross(ls, [(0.09375, 89.25, -179.9375, 89.25)])
    assert back.piece.tolist() == [0]
    assert back.lat[0] == 89.25 and abs(back.lon[0] - 0.125) < 1e-9
    assert back.step_direction[0] == 1 - ev.step_direction[0]


def test_vertex_hit_counted_once():
    ls = _set(_line("v", [(5.0, 4.0), (5.0, 5.0), (5.0, 6.0)]))
    assert ls.n_pieces == 2
    ev = _cross(ls, [(4.5, 5.0, 5.5, 5.0)])
    assert ev.piece.tolist() == [1]                 # s == 0 on the second piece owns the vertex
    assert ev.frac.tolist() == [0.5]


def test_open_line_end_vertex_owned():
    ls = _set(MERID)
    assert ls.piece_owns_end.tolist() == [True]
    assert _cross(ls, [(4.5, 6.0, 5.5, 6.0)]).piece.tolist() == [0]    # the last vertex
    assert _cross(ls, [(4.5, 4.0, 5.5, 4.0)]).piece.tolist() == [0]    # the first vertex
    assert _cross(ls, [(4.5, 6.001, 5.5, 6.001)]).particle.size == 0


def test_closed_polyline_closing_vertex_once():
    ring = _line("r", [(5.0, 4.0), (6.0, 4.0), (6.0, 5.0), (5.0, 5.0), (5.0, 4.0)])
    ls = _set(ring)
    assert ls.n_pieces == 4 and not ls.piece_owns_end.any()
    ev = _cross(ls, [(4.5, 3.5, 5.5, 4.5)])         # the diagonal through the closing vertex
    assert ev.piece.tolist() == [0]                 # the first piece's start owns it
    assert ev.frac.tolist() == [0.5]
    # a closing vertex written in another longitude branch closes the ring as well
    ring360 = _line("r", [(5.0, 4.0), (6.0, 4.0), (6.0, 5.0), (5.0, 5.0), (365.0, 4.0)])
    assert not _set(ring360).piece_owns_end.any()


def test_touch_from_minus_and_return_counts_two():
    ls = _set(_line("m", [(5.0, 6.0), (5.0, 4.0)]))     # southward: west is its - side
    e1 = _cross(ls, [(4.875, 5.0, 5.0, 5.0)])
    e2 = _cross(ls, [(5.0, 5.0, 4.875, 5.0)])
    assert e1.frac.tolist() == [1.0] and e2.frac.tolist() == [0.0]
    assert np.signbit(e2.frac).tolist() == [False]
    assert e1.step_direction.tolist() == [0] and e2.step_direction.tolist() == [1]


def test_touch_from_plus_counts_none():
    ls = _set(MERID)                                       # northward: west is its + side
    assert _cross(ls, [(4.875, 5.0, 5.0, 5.0)]).particle.size == 0
    assert _cross(ls, [(5.0, 5.0, 4.875, 5.0)]).particle.size == 0


def test_collinear_motion_counts_none():
    # Both ends have d = 0, the same side under d >= 0 and under d > 0, so the
    # side mutant M4f leaves this green; it is red under a sign-product rule
    # (d0 * d1 > 0 -> no crossing, M4k), which counts motion along the line.
    ls = _set(MERID)
    assert _cross(ls, [(5.0, 4.5, 5.0, 5.5)]).particle.size == 0
    assert _cross(ls, [(5.0, 3.5, 5.0, 6.5)]).particle.size == 0


def test_two_crossings_in_one_step_ordered():
    east = _line("east", [(5.25, 4.0), (5.25, 6.0)])     # piece 0
    west = _line("west", [(5.0, 4.0), (5.0, 6.0)])       # piece 1
    ls = _set(east, west)
    ev = _cross(ls, [(4.75, 5.0, 5.5, 5.0), (5.5, 5.0, 4.75, 5.0)])
    assert ev.particle.tolist() == [0, 0, 1, 1]
    assert ev.ordinal.tolist() == [0, 1, 0, 1]
    assert ev.piece.tolist() == [1, 0, 0, 1]            # by frac, not by piece index
    assert ev.frac[0] < ev.frac[1] and ev.frac[2] < ev.frac[3]
    assert ev.lon.tolist() == [5.0, 5.25, 5.25, 5.0]


def test_piece_in_two_hash_cells_counted_once():
    ls = _set(_line("d", [(5.0, 4.0), (6.0, 5.0)]), max_piece_km=1e4, hash_cell_deg=0.125)
    assert ls.n_pieces == 1 and len(_cells(ls)[0]) >= 64
    ev = _cross(ls, [(5.25, 4.75, 5.75, 4.25)])         # its bounding box covers 16 cells of the piece
    assert ev.piece.tolist() == [0] and ev.frac.tolist() == [0.5]


def test_densify():
    ls = L.build_line_set([_line("d", [(10.0, 4.0), (10.0, 4.9), (10.0, 4.94)],
                                 segment_ids=[7, 3, 9])], max_piece_km=5.0)
    assert ls.n_pieces == 22                                 # 100.008 km -> 21 pieces, 4.4 km -> 1
    assert ls.piece_segment.tolist() == [7] * 21 + [3]
    assert ls.n_segments == 10                               # the largest declared id + 1
    assert ls.piece_line.tolist() == [0] * 22
    assert ls.piece_owns_end.tolist() == [False] * 21 + [True]
    assert ls.lat_a[0] == 4.0 and ls.lat_b[20] == 4.9 and ls.lat_a[21] == 4.9 and ls.lat_b[21] == 4.94
    assert np.array_equal(ls.lat_b[:-1], ls.lat_a[1:]) and np.array_equal(ls.lon_b[:-1], ls.lon_a[1:])
    np.testing.assert_allclose(np.diff(ls.lat_a[:21]), 0.9 / 21, rtol=0, atol=1e-12)
    ls = L.build_line_set([_line("d", [(10.0, 4.0), (10.0, 4.9), (10.0, 4.94)])], max_piece_km=5.0)
    assert ls.piece_segment.tolist() == [0] * 21 + [1] and ls.n_segments == 2
    # a zonal edge is shortened by cos(lat_mid): 1 degree at lat 60 = 55.56 km -> 12 pieces
    ls = L.build_line_set([_line("z", [(0.0, 60.0), (1.0, 60.0)])], max_piece_km=5.0)
    assert ls.n_pieces == 12
    # across the antimeridian the pieces follow the wrapped longitude difference
    ls = L.build_line_set([_line("w", [(179.0, 0.0), (-179.0, 0.0)])], max_piece_km=5.0)
    assert ls.n_pieces == math.ceil(2 * 111.12 / 5.0)
    assert np.all(wrap180(ls.lon_b - ls.lon_a) > 0)
    assert ls.lon_a[0] == 179.0 and ls.lon_b[-1] == -179.0


def _piece_km(ls):
    """The length of every piece by the builder's own formula, at the piece's
    own mid-latitude."""
    dl = wrap180(ls.lon_b - ls.lon_a)
    dy = ls.lat_b - ls.lat_a
    mid = 0.5 * (ls.lat_a + ls.lat_b)
    return L.KM_PER_DEG * np.sqrt((dl * np.cos(np.radians(mid))) ** 2 + dy ** 2)


@pytest.mark.parametrize("coords", [
    [(0.0, 30.0), (90.0, 60.0)],          # poleward: the south end is longer than the middle
    [(90.0, -60.0), (0.0, -30.0)],        # the same in the south, towards the equator
    [(170.0, 10.0), (-100.0, 70.0)],      # across the antimeridian
    [(0.0, -50.0), (120.0, 40.0)],        # across the equator: the longitude scale is 1
], ids=["north", "south", "antimeridian", "equator"])
def test_densified_pieces_never_exceed_max_piece_km(coords):
    """The piece count of an edge uses the largest cosine along it (1 when the
    edge crosses the equator, else the cosine of its latitude nearest the
    equator), so no piece is longer than ``max_piece_km``; the input-size
    estimate counts the same pieces."""
    from kelp.statistics.config import _line_counts

    ls = L.build_line_set([_line("s", coords)], max_piece_km=500.0)
    assert _piece_km(ls).max() <= 500.0 * (1.0 + 1e-12)
    spec = {"inline": ({"name": "s", "coords": tuple(tuple(c) for c in coords),
                        "depth_range": None, "segment_ids": None},)}
    assert _line_counts(spec, 500.0) == (1, 1, ls.n_pieces)


def test_densify_count_of_a_slanted_edge():
    """(0, 30) -> (90, 60) at 500 km: 19 pieces with the cosine of 30 degrees
    (the mid-latitude cosine gave 16, the longest of them 575 km)."""
    ls = L.build_line_set([_line("s", [(0.0, 30.0), (90.0, 60.0)])], max_piece_km=500.0)
    n = math.ceil(L.KM_PER_DEG * math.hypot(90.0 * math.cos(math.radians(30.0)), 30.0) / 500.0)
    assert ls.n_pieces == n == 19
    # the subdivision stays on the edge: equal steps in (lon, lat)
    np.testing.assert_allclose(np.diff(ls.lon_a), 90.0 / n, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.diff(ls.lat_a), 30.0 / n, rtol=0, atol=1e-12)


def test_exact_arrival_at_open_end_counts():
    """A step that ends exactly on the open end vertex is decided with the end
    point itself (s == 1), not with the point interpolated at frac 1 (which
    rounds to s = 1 + 2 ulp and dropped the event)."""
    ls = _set(_line("e", [(0.0, 0.0), (0.0, 0.01)]))      # west is the + side
    arrive = _cross(ls, [(0.01, -0.04, 0.0, 0.01)])          # from the - side onto the end
    assert arrive.piece.tolist() == [0] and arrive.frac.tolist() == [1.0]
    assert arrive.lon.tolist() == [0.0] and arrive.lat.tolist() == [0.01]
    assert arrive.step_direction.tolist() == [0]
    leave = _cross(ls, [(0.0, 0.01, 0.01, -0.04)])           # and back to the - side
    assert leave.piece.tolist() == [0] and leave.frac.tolist() == [0.0]
    assert leave.step_direction.tolist() == [1]


@pytest.mark.xfail(strict=True, reason=(
    "known weak spot of the fixed rule: an interior shared vertex met at an inexact "
    "frac (3/11) is decided with the interpolated point in each piece's own chart; "
    "here s = 1.0 on the first piece (not owned) and s = -5.6e-17 on the second, so "
    "no piece owns the hit (0 events instead of 1)"))
def test_shared_vertex_at_an_inexact_frac_known_tie():
    ls = _set(_line("v", [(0.0, 0.0), (0.0, 1.0 / 32), (0.0, 1.0 / 16)]))
    ev = _cross(ls, [(3.0 / 1024, 17.0 / 1024, -8.0 / 1024, 72.0 / 1024)])   # meets (0, 1/32) at 3/11
    assert ev.piece.tolist() == [1]


def test_polar_step_just_short_of_a_half_turn():
    """A step from 0 to -180 + 1 ulp near the pole goes west through -90: its
    displacement keeps its sign (the old wrap gave +180 + 1 ulp, east through +90)."""
    ls = _set(_line("w", [(-90.0, 89.99), (-90.0, 89.9995)]),
              _line("e", [(90.0, 89.99), (90.0, 89.9995)]))
    west = np.nextafter(-180.0, 0.0)
    assert west == -179.99999999999997
    ev = _cross(ls, [(0.0, 89.999, west, 89.999), (0.0, 89.999, -west, 89.999)])
    assert ev.particle.tolist() == [0, 1]
    assert ls.piece_line[ev.piece].tolist() == [0, 1]       # w, then e
    assert abs(ev.lon[0] + 90.0) < 1e-9 and abs(ev.lon[1] - 90.0) < 1e-9


def test_repeated_terminal_vertex_keeps_the_open_end():
    plain = _set(_line("t", [(0.0, 0.0), (0.0, 0.03125)]))
    repeated = _set(_line("t", [(0.0, 0.0), (0.0, 0.03125), (0.0, 0.03125)]))
    assert repeated.n_pieces == 1 and repeated.piece_owns_end.tolist() == [True]
    step = [(-0.0078125, 0.03125, 0.0078125, 0.03125)]      # through the end vertex
    for ls in (plain, repeated):
        ev = _cross(ls, step)
        assert ev.piece.tolist() == [0] and ev.frac.tolist() == [0.5]
    # a repeated interior vertex: no piece, the other edges keep their indices
    inner = _set(_line("i", [(0.0, 0.0), (0.0, 0.5), (0.0, 0.5), (0.0, 1.0)]))
    assert inner.n_pieces == 2 and inner.piece_segment.tolist() == [0, 2]
    assert inner.piece_owns_end.tolist() == [False, True] and inner.n_segments == 3
    with pytest.raises(ValueError, match="line 'z' has no edge of nonzero length"):
        _set(_line("z", [(1.0, 1.0), (1.0, 1.0)]))


def test_event_at_an_endpoint_is_the_endpoint():
    """At frac 0 and 1 the event carries the step's start or end itself, so a
    half-open box that starts there labels it (interpolating at frac 1 gave
    -0.02 + 0.03 = 0.009999999999999998, outside the box)."""
    from kelp.statistics.grids import boxes_label
    box = [(0.01, 1.0, -1.0, 1.0)]
    one = np.ones(1, dtype=bool)
    h = L.find_horizon_crossings(1000.0, np.array([-0.02]), np.array([0.0]), np.array([900.0]),
                                 np.array([0.01]), np.array([0.0]), np.array([1000.0]), one)
    assert h.frac.tolist() == [1.0] and h.lon.tolist() == [0.01] and h.z.tolist() == [1000.0]
    assert boxes_label(h.lon, h.lat, box).tolist() == [0]
    ls = _set(_line("s", [(0.01, 1.0), (0.01, -1.0)]))       # southward: west is the - side
    ev = _cross(ls, [(-0.02, 0.0, 0.01, 0.0)], z0=[0.1], z1=[0.7])
    assert ev.frac.tolist() == [1.0] and ev.lon.tolist() == [0.01] and ev.z.tolist() == [0.7]
    assert boxes_label(ev.lon, ev.lat, box).tolist() == [0]
    ev = _cross(ls, [(0.01, 0.0, -0.02, 0.0)], z0=[0.7], z1=[0.1])
    assert ev.frac.tolist() == [0.0] and ev.lon.tolist() == [0.01] and ev.z.tolist() == [0.7]
    # the end in another longitude branch is normalised after the copy
    ev = _cross(ls, [(359.98, 0.0, 360.01, 0.0)])
    assert ev.frac.tolist() == [1.0] and ev.lon[0] == L._norm_lon(360.01)


def test_segment_axis_covers_declared_ids():
    ls = _set(_line("s", [(5.0, 4.0), (5.0, 6.0)], segment_ids=[2, 9]))
    assert ls.piece_segment.tolist() == [2] and ls.n_segments == 10
    ls = _set(_line("a", [(5.0, 4.0), (5.0, 6.0)], segment_ids=[2, 9]),
              _line("b", [(6.0, 4.0), (6.0, 5.0), (6.0, 6.0)]))
    assert ls.n_segments == 10


def test_depth_interpolated_at_frac():
    ev = _cross(_set(MERID), [(4.75, 5.0, 5.25, 5.0)], z0=[10.0], z1=[30.0])
    assert ev.frac.tolist() == [0.5] and ev.z.tolist() == [20.0]


def test_horizon_rule():
    seqs = [(900.0, 1000.0, 1100.0), (1100.0, 1000.0, 900.0),
            (900.0, 1000.0, 900.0), (1100.0, 1000.0, 1100.0)]
    z = np.array(seqs)
    lon = np.full(4, 5.0)
    lat = np.full(4, 5.0)
    ok = np.ones(4, dtype=bool)
    s0 = L.find_horizon_crossings(1000.0, lon, lat, z[:, 0], lon, lat, z[:, 1], ok)
    s1 = L.find_horizon_crossings(1000.0, lon, lat, z[:, 1], lon, lat, z[:, 2], ok)
    assert s0.particle.tolist() == [0, 2] and s1.particle.tolist() == [1, 2]
    assert s0.frac.tolist() == [1.0, 1.0] and s1.frac.tolist() == [0.0, 0.0]
    assert not np.signbit(s1.frac).any()
    assert s0.step_direction.tolist() == [0, 0] and s1.step_direction.tolist() == [1, 1]
    assert s0.piece.tolist() == [0, 0] and s0.ordinal.tolist() == [0, 0]
    assert s0.z.tolist() == [1000.0, 1000.0]
    for f, dt in _EVENT_DTYPES.items():
        assert getattr(s0, f).dtype == dt, f
    # interpolated position from the lifted chart, across the antimeridian
    h = L.find_horizon_crossings(15.0, np.array([179.75]), np.array([1.0]), np.array([10.0]),
                                 np.array([-179.75]), np.array([3.0]), np.array([20.0]),
                                 np.ones(1, dtype=bool))
    assert h.frac.tolist() == [0.5] and h.lon.tolist() == [-180.0] and h.lat.tolist() == [2.0]


def test_leg_cut_at_touch():
    ls = _set(_line("m", [(5.0, 6.0), (5.0, 4.0)]))
    both = _cross(ls, [(4.875, 5.0, 5.0, 5.0), (5.0, 5.0, 4.875, 5.0)])
    alone = _cross(ls, [(5.0, 5.0, 4.875, 5.0)])
    assert both.particle.tolist() == [0, 1]
    for f in _EVENT_FIELDS:
        if f != "particle":
            assert np.array_equal(getattr(both, f)[1:], getattr(alone, f)), f


def test_unmoved_and_ineligible():
    ls = _set(MERID)
    ev = _cross(ls, [(4.75, 5.0, 5.25, 5.0), (5.0, 5.0, 5.0, 5.0), (4.75, 5.0, 5.25, 5.0)],
                eligible=[False, True, True])
    assert ev.particle.tolist() == [2]
    h = L.find_horizon_crossings(1000.0, np.full(2, 5.0), np.full(2, 5.0), np.array([900.0, 1000.0]),
                                 np.full(2, 5.0), np.full(2, 5.0), np.array([1100.0, 1000.0]),
                                 np.array([False, True]))
    assert h.particle.size == 0


def _random_case(seed, n_steps=4000):
    rng = np.random.default_rng(seed)
    lines = [
        _line("a", [(170.0, -2.0), (179.5, 0.5), (-175.0, 1.0), (-170.0, -1.5)], segment_ids=[0, 1, 2, 0]),
        _line("b", [(5.0, 4.0), (5.0, 5.0), (5.0, 6.0)]),
        _line("ring", [(10.0, 10.0), (12.0, 10.0), (12.0, 12.0), (10.0, 12.0), (10.0, 10.0)]),
        _line("pole", [(-30.0, 88.0), (60.0, 89.6), (150.0, 88.5)]),
    ]
    anchors = np.array([(175.0, 0.0), (5.0, 5.0), (11.0, 11.0), (20.0, 89.0), (-179.0, 1.0)])
    pick = rng.integers(0, anchors.shape[0], n_steps)
    lon0 = anchors[pick, 0] + rng.uniform(-3, 3, n_steps)
    lat0 = np.clip(anchors[pick, 1] + rng.uniform(-2, 2, n_steps), -90, 90)
    scale = np.where(rng.uniform(size=n_steps) < 0.1, 60.0, 1.5)
    lon1 = lon0 + rng.uniform(-1, 1, n_steps) * scale
    lat1 = np.clip(lat0 + rng.uniform(-1, 1, n_steps), -90, 90)
    lon0 = lon0 + 360.0 * rng.integers(-1, 2, n_steps)      # mixed longitude branches
    lon1 = lon1 + 360.0 * rng.integers(-1, 2, n_steps)
    z0 = rng.uniform(0, 100, n_steps)
    z1 = rng.uniform(0, 100, n_steps)
    eligible = rng.uniform(size=n_steps) < 0.95
    return lines, (lon0, lat0, z0, lon1, lat1, z1, eligible)


def test_hash_cell_size_does_not_change_events():
    lines, args = _random_case(11)
    ref = L.find_crossings(L.build_line_set(lines, max_piece_km=20.0, hash_cell_deg=60.0), *args)
    assert ref.particle.size > 200
    for cell in (None, 0.05, 1.0):
        ev = L.find_crossings(L.build_line_set(lines, max_piece_km=20.0, hash_cell_deg=cell), *args)
        _assert_events_equal(ev, ref)


def test_python_fallback_agrees(monkeypatch):
    lines, args = _random_case(5, n_steps=1500)
    ls = L.build_line_set(lines, max_piece_km=20.0)
    ev = L.find_crossings(ls, *args)
    depth = 50.0
    hz = L.find_horizon_crossings(depth, *args)
    assert ev.particle.size > 50 and hz.particle.size > 50
    with monkeypatch.context() as m:
        for name in L._KERNELS:
            m.setattr(L, name, getattr(getattr(L, name), "py_func", getattr(L, name)))
        m.setattr(L, "wrap180", getattr(L.wrap180, "py_func", L.wrap180))
        ev_py = L.find_crossings(ls, *args)
        hz_py = L.find_horizon_crossings(depth, *args)
    _assert_events_equal(ev, ev_py)
    _assert_events_equal(hz, hz_py)


def test_no_particles():
    e = np.empty(0)
    for ev in (L.find_crossings(_set(MERID), e, e, e, e, e, e, np.empty(0, dtype=bool)),
               L.find_horizon_crossings(10.0, e, e, e, e, e, e, np.empty(0, dtype=bool))):
        for f, dt in _EVENT_DTYPES.items():
            a = getattr(ev, f)
            assert a.shape == (0,) and a.dtype == dt, f


def test_end_side_equals_next_start_side():
    """A step that ends within 1e-12 deg of a piece and the next step that starts
    there see the end point on the same side: over the two steps the piece is
    crossed an odd number of times exactly when the outer points are on opposite
    sides."""
    rng = np.random.default_rng(2026)
    n_lines = 25
    lines = []
    for k in range(n_lines):
        a = np.array([rng.uniform(-180, 180), rng.uniform(-70, 70)])
        ang = rng.uniform(0, 2 * np.pi)
        length = rng.uniform(0.2, 1.0)
        b = a + length * np.array([np.cos(ang), np.sin(ang)])
        lines.append(_line(f"l{k}", [tuple(a), tuple(b)]))
    ls = L.build_line_set(lines, max_piece_km=1e4)
    assert ls.n_pieces == n_lines
    n = 10000
    q = rng.integers(0, n_lines, n)
    la, pa = ls.lon_a[q], ls.lat_a[q]
    ub, vb = wrap180(ls.lon_b[q] - la), ls.lat_b[q] - pa
    norm = np.hypot(ub, vb)
    tx, ty = ub / norm, vb / norm                    # along the piece
    nx, ny = -ty, tx                                 # towards its + side (left)
    t = rng.uniform(0.3, 0.7, n) * norm
    off = rng.choice([-1.0, 1.0], n) * 10.0 ** rng.uniform(-18, -12, n)
    lon1 = la + t * tx + off * nx + 360.0 * rng.integers(-1, 2, n)
    lat1 = pa + t * ty + off * ny
    side0 = rng.choice([-1.0, 1.0], n)
    side2 = rng.choice([-1.0, 1.0], n)
    d0 = rng.uniform(0.01, 0.05, n)
    d2 = rng.uniform(0.01, 0.05, n)
    j0 = rng.uniform(-0.02, 0.02, n)
    j2 = rng.uniform(-0.02, 0.02, n)
    lon0 = lon1 + side0 * d0 * nx + j0 * tx + 360.0 * rng.integers(-1, 2, n)
    lat0 = lat1 + side0 * d0 * ny + j0 * ty
    lon2 = lon1 + side2 * d2 * nx + j2 * tx + 360.0 * rng.integers(-1, 2, n)
    lat2 = lat1 + side2 * d2 * ny + j2 * ty
    z = np.zeros(n)
    ok = np.ones(n, dtype=bool)
    e1 = L.find_crossings(ls, lon0, lat0, z, lon1, lat1, z, ok)
    e2 = L.find_crossings(ls, lon1, lat1, z, lon2, lat2, z, ok)
    hits = np.zeros(n, dtype=np.int64)
    for ev in (e1, e2):
        own = ev.piece == q[ev.particle]
        np.add.at(hits, ev.particle[own], 1)
    expected_odd = side0 != side2
    assert np.array_equal(hits % 2 == 1, expected_odd)
    assert np.all(hits[expected_odd] == 1)


# ---------------------------------------------------------------------------
# Building the line set
# ---------------------------------------------------------------------------

def test_refusals():
    with pytest.raises(ValueError, match="duplicate line name 'm'"):
        _set(MERID, _line("m", [(6.0, 4.0), (6.0, 6.0)]))
    with pytest.raises(ValueError, match="fewer than two vertices"):
        _set(_line("one", [(5.0, 4.0)]))
    with pytest.raises(ValueError, match="depth_range"):
        _set(_line("d", [(5.0, 4.0), (5.0, 6.0)], depth_range=(50.0, 50.0)))
    with pytest.raises(ValueError, match="segment_ids"):
        _set(_line("s", [(5.0, 4.0), (5.0, 6.0)], segment_ids=[0, 1, 2]))
    with pytest.raises(ValueError, match="at least one"):
        _set()


def test_high_latitude_line_accepted():
    ls = _set(_line("h", [(0.0, 88.5), (0.0, 89.5)]))
    ev = _cross(ls, [(-0.5, 89.25, 0.5, 89.25)])
    assert ev.piece.tolist() == [0] and ev.frac.tolist() == [0.5]


def test_geojson_equals_inline(tmp_path):
    feats = [
        {"type": "Feature", "properties": {"name": "west", "depth_range": [0, 50],
                                            "segment_ids": [0, 2, 1]},
         "geometry": {"type": "LineString", "coordinates": [[-10.0, 60.0], [-9.0, 61.5], [-8.5, 62.0]]}},
        {"type": "Feature", "properties": {"name": "east"},
         "geometry": {"type": "LineString", "coordinates": [[170.0, -5.0, 0.0], [-170.0, -5.0, 0.0]]}},
    ]
    path = tmp_path / "sections.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))
    inline = ({"name": "west", "coords": ((-10.0, 60.0), (-9.0, 61.5), (-8.5, 62.0)),
               "depth_range": (0.0, 50.0), "segment_ids": (0, 2, 1)},
              {"name": "east", "coords": ((170.0, -5.0), (-170.0, -5.0)),
               "depth_range": None, "segment_ids": None})
    from_file = L.load_lines({"file": path})
    from_inline = L.load_lines({"inline": inline})
    assert [p["name"] for p in from_file] == ["west", "east"]
    for p in from_file + from_inline:
        assert p["coords"].dtype == np.float64 and p["coords"].shape[1] == 2
        assert p["segment_ids"] is None or p["segment_ids"].dtype == np.int32
    a = L.build_line_set(from_file)
    b = L.build_line_set(from_inline)
    assert a.names == b.names == ("west", "east")
    for f in dataclasses.fields(L.LineSet):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray):
            assert x.dtype == y.dtype and np.array_equal(x, y), f.name
        elif f.name == "_hash":
            for u, w in zip(x, y):
                assert np.array_equal(u, w), f.name
        else:
            assert x == y, f.name
    assert a.depth_lo.tolist() == [0.0, -np.inf] and a.depth_hi.tolist() == [50.0, np.inf]
    assert a.n_segments == 3
    assert not a.lon_a.flags.writeable
    with pytest.raises(ValueError, match="LineString"):
        bad = tmp_path / "bad.geojson"
        bad.write_text(json.dumps({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {"name": "x"},
             "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 0]]]}}]}))
        L.load_lines({"file": bad})
