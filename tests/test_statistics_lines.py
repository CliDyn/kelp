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
from fractions import Fraction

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


_EPS = Fraction(1, 2 ** 200)                # the shift (+eps, +eps**2) as exact numbers


def _turns(d):
    """The whole turns ``n`` that bring the exact difference ``d`` into (-180, 180]."""
    return -math.ceil((d - 180) / 360)


def _exact_pieces(coords):
    """The pieces ``(A, B)`` of a polyline as exact numbers, written out from the rule: the
    longitude is carried continuously along the line; an edge of zero length (the float test
    of the line set) gives no piece; a piece ends on the start of the piece that follows; a
    closed line (last vertex = first within two units in the last place, in any longitude
    branch) ends on its first vertex plus whole turns."""
    lon = [float(c[0]) for c in coords]
    lat = [float(c[1]) for c in coords]
    pieces = []
    turn = 0
    for i in range(len(coords) - 1):
        start = Fraction(lon[i]) + 360 * turn
        turn += _turns(Fraction(lon[i + 1]) - Fraction(lon[i]))
        if wrap180(lon[i + 1] - lon[i]) == 0.0 and lat[i + 1] == lat[i]:
            continue
        pieces.append([(start, Fraction(lat[i])), (Fraction(lon[i + 1]) + 360 * turn, Fraction(lat[i + 1]))])
    for q in range(len(pieces) - 1):
        pieces[q][1] = pieces[q + 1][0]
    gap = Fraction(float(wrap180(lon[-1] - lon[0])))
    if lat[-1] == lat[0] and abs(gap) <= 2 * Fraction(math.ulp(max(abs(lon[0]), abs(lon[-1]), 360.0))):
        first, last = pieces[0][0], pieces[-1][1]
        pieces[-1][1] = (first[0] + 360 * round((last[0] - first[0]) / 360), first[1])
    return pieces


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _images(pieces, x0, x1):
    """The images of a step from ``x0`` to ``x1`` that can meet the pieces."""
    lo = min(min(a[0], b[0]) for a, b in pieces)
    hi = max(max(a[0], b[0]) for a, b in pieces)
    return [k for k in range(-6, 7) if max(x0, x1) + 360 * k >= lo - 1 and min(x0, x1) + 360 * k <= hi + 1]


def _exact_events(coords, p0, p1):
    """``[(piece, step_direction)]`` of the step: exact arithmetic on the exact pieces and on
    every image of the step, both step ends moved by ``(eps, eps**2)``."""
    pieces = _exact_pieces(coords)
    x0, x1 = Fraction(p0[0]), Fraction(p1[0])
    x1 += 360 * _turns(x1 - x0)
    y0, y1 = Fraction(p0[1]), Fraction(p1[1])
    if (x0, y0) == (x1, y1):
        return []
    out = []
    for image in _images(pieces, x0, x1):
        q0 = (x0 + 360 * image + _EPS, y0 + _EPS * _EPS)
        q1 = (x1 + 360 * image + _EPS, y1 + _EPS * _EPS)
        for k, (a, b) in enumerate(pieces):
            d0, d1 = _orient(a, b, q0), _orient(a, b, q1)
            ea, eb = _orient(q0, q1, a), _orient(q0, q1, b)
            assert d0 != 0 and d1 != 0 and ea != 0 and eb != 0
            if (d0 > 0) != (d1 > 0) and (ea > 0) != (eb > 0):
                out.append((k, 0 if d1 > 0 else 1))
    return sorted(out)


def _exact_winding(ring, p):
    """Winding number of the closed ring (no turn around the globe) around the shifted point,
    summed over the images of the point."""
    pieces = _exact_pieces(ring)
    assert pieces[-1][1] == pieces[0][0]
    x = Fraction(p[0])
    total = 0
    for image in _images(pieces, x, x):
        q = (x + 360 * image + _EPS, Fraction(p[1]) + _EPS * _EPS)
        for a, b in pieces:
            if a[1] <= q[1] < b[1] and _orient(a, b, q) > 0:
                total += 1
            elif b[1] <= q[1] < a[1] and _orient(a, b, q) < 0:
                total -= 1
    return total


def _per_step(ev, n):
    """Sorted ``(piece, step_direction)`` of every step."""
    out = [[] for _ in range(n)]
    for p, q, d in zip(ev.particle.tolist(), ev.piece.tolist(), ev.step_direction.tolist()):
        out[p].append((q, d))
    return [sorted(x) for x in out]


def _net(ev, n):
    net = np.zeros(n, dtype=np.int64)
    np.add.at(net, ev.particle, 1 - 2 * ev.step_direction.astype(np.int64))
    return net


SQUARE = [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)]                 # counter-clockwise: inside is its + side
RINGS = {
    "square": SQUARE,
    "square_clockwise": SQUARE[::-1],
    "square_midpoints": [(0, 0), (.5, 0), (1, 0), (1, .5), (1, 1), (.5, 1), (0, 1), (0, .5), (0, 0)],
    "ell": [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2), (0, 0)],
    "triangle": [(0, 0), (2, 1), (1, 3), (0, 0)],
    "notch": [(0, 0), (2, 0), (1, 1), (2, 2), (0, 2), (0, 0)],
}
OPEN = {
    "bent": [(0, 0), (1, 1), (2, 1), (2, 2.5)],
    "spike": [(0, 0), (1, 0), (1, 1), (1, 0), (2, 0)],
    "meridian": [(1, -1), (1, 0.5), (1, 2)],
}
_AXIS = [-1.0 + 0.5 * i for i in range(9)]
LATTICE = [(x, y) for x in _AXIS for y in _AXIS]                   # 81 points, half of them on a line
PAIRS = [(a[0], a[1], b[0], b[1]) for a in LATTICE for b in LATTICE if a != b]   # 6480 steps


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
    ls = _set(_line("v", [(5.0, 4.0), (5.0, 5.0), (5.0, 6.0)], segment_ids=[3, 7, 0]))
    assert ls.n_pieces == 2 and ls.lon_e.tolist() == [5.0, 5.0] and ls.turn_e.tolist() == [0, 0]
    ev = _cross(ls, [(4.5, 5.0, 5.5, 5.0), (5.5, 5.0, 4.5, 5.0), (4.5, 4.5, 5.5, 5.5), (5.5, 5.5, 4.5, 4.5),
                     (4.5, 5.5, 5.5, 4.5)], z0=[10.0] * 5, z1=[30.0] * 5)
    assert ev.particle.tolist() == [0, 1, 2, 3, 4]
    assert ev.piece.tolist() == [1, 1, 0, 0, 1]
    assert ls.piece_segment[ev.piece].tolist() == [7, 7, 3, 3, 7]
    assert ev.frac.tolist() == [0.5] * 5
    assert ev.step_direction.tolist() == [1, 0, 1, 0, 1]
    assert ev.z.tolist() == [20.0] * 5


def test_step_through_an_open_end_vertex():
    # the step moved north misses the top end and meets the bottom end; a rising
    # step through the top end meets the line, a falling one does not
    ls = _set(MERID)
    assert ls.lon_e.tolist() == [5.0] and ls.turn_a.tolist() == [0] and ls.turn_e.tolist() == [0]
    ev = _cross(ls, [(4.5, 6.0, 5.5, 6.0), (4.5, 4.0, 5.5, 4.0), (4.5, 6.001, 5.5, 6.001),
                     (4.5, 5.5, 5.5, 6.5), (4.5, 6.5, 5.5, 5.5)])
    assert ev.particle.tolist() == [1, 3]


def test_closed_polyline_closing_vertex_once():
    ring = _line("r", [(5.0, 4.0), (6.0, 4.0), (6.0, 5.0), (5.0, 5.0), (5.0, 4.0)])
    ls = _set(ring)
    assert ls.n_pieces == 4 and ls.lon_e.tolist() == [6.0, 6.0, 5.0, 5.0] and not ls.turn_e.any()
    ev = _cross(ls, [(4.5, 3.5, 5.5, 4.5)])         # the diagonal through the closing vertex
    assert ev.piece.tolist() == [0]                 # the displaced step meets the first piece
    assert ev.frac.tolist() == [0.5]
    back = _cross(ls, [(5.5, 4.5, 4.5, 3.5)])
    assert back.piece.tolist() == [0] and back.step_direction[0] == 1 - ev.step_direction[0]
    # a closing vertex written in another longitude branch closes the ring as well
    ring360 = _line("r", [(5.0, 4.0), (6.0, 4.0), (6.0, 5.0), (5.0, 5.0), (365.0, 4.0)])
    ls360 = _set(ring360)
    assert ls360.lon_e.tolist() == [6.0, 6.0, 5.0, 5.0] and not ls360.turn_e.any()    # the first vertex itself


def test_collinear_motion_counts_none():
    # Both ends of a step along the line lie on it and take one side from the
    # shift (east of the line), so motion along the line is no crossing; a step
    # that then leaves the line to the west crosses it, one to the east does not.
    ls = _set(MERID)
    assert _cross(ls, [(5.0, 4.5, 5.0, 5.5)]).particle.size == 0
    assert _cross(ls, [(5.0, 3.5, 5.0, 6.5)]).particle.size == 0
    assert _cross(ls, [(5.0, 4.5, 5.0, 5.0), (5.0, 5.0, 4.9, 5.2), (5.0, 5.0, 5.1, 5.2)]).particle.tolist() == [1]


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
    assert ls.lon_e.tolist() == ls.lon_b.tolist() and not ls.turn_a.any() and not ls.turn_e.any()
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


def test_exact_arrival_at_an_open_end():
    """A step that ends exactly on the open end vertex: the end vertex counts as
    east of the line, so reached from the west it is a crossing (at ``frac`` 1,
    with the end point itself), from the east none."""
    ls = _set(_line("e", [(0.0, 0.0), (0.0, 0.01)]))      # west is the + side
    ev = _cross(ls, [(0.01, -0.04, 0.0, 0.01), (0.0, 0.01, 0.01, -0.04),
                     (-0.01, -0.04, 0.0, 0.01), (0.0, 0.01, -0.01, -0.04)])
    assert ev.particle.tolist() == [2, 3] and ev.frac.tolist() == [1.0, 0.0]
    assert ev.lon.tolist() == [0.0, 0.0] and ev.lat.tolist() == [0.01, 0.01]
    assert ev.step_direction.tolist() == [1, 0]


def test_shared_vertex_at_an_inexact_frac_counts_once():
    """An interior shared vertex met at an inexact ``frac`` (3/11): one event, on
    the piece the displaced step meets."""
    ls = _set(_line("v", [(0.0, 0.0), (0.0, 1.0 / 32), (0.0, 1.0 / 16)]))
    ev = _cross(ls, [(3.0 / 1024, 17.0 / 1024, -8.0 / 1024, 72.0 / 1024)])   # meets (0, 1/32) at 3/11
    assert ev.piece.tolist() == [1] and ev.step_direction.tolist() == [0]
    assert ev.frac.tolist() == [3.0 / 11.0]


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
    assert repeated.n_pieces == 1 and repeated.lon_e.tolist() == [0.0]
    # through the end vertex: due east (misses the line), and rising (meets it)
    steps = [(-0.0078125, 0.03125, 0.0078125, 0.03125), (-0.0078125, 0.0234375, 0.0078125, 0.0390625)]
    for ls in (plain, repeated):
        ev = _cross(ls, steps)
        assert ev.particle.tolist() == [1] and ev.piece.tolist() == [0] and ev.frac.tolist() == [0.5]
    # a repeated interior vertex: no piece, the other edges keep their indices
    inner = _set(_line("i", [(0.0, 0.0), (0.0, 0.5), (0.0, 0.5), (0.0, 1.0)]))
    assert inner.n_pieces == 2 and inner.piece_segment.tolist() == [0, 2]
    assert inner.lon_e.tolist() == [0.0, 0.0] and inner.n_segments == 3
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
    # (360.25 is 0.25 + 360 exactly; float(360.01) is not float(0.01) + 360 and ends short of the line)
    quarter = _set(_line("q", [(0.25, 1.0), (0.25, -1.0)]))
    ev = _cross(quarter, [(359.5, 0.0, 360.25, 0.0), (359.98, 0.0, 360.01, 0.0)])
    assert ev.particle.tolist() == [0] and ev.frac.tolist() == [1.0] and ev.lon.tolist() == [0.25]
    assert _cross(ls, [(359.98, 0.0, 360.01, 0.0)]).particle.size == 0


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


@pytest.mark.parametrize("name", list(RINGS) + list(OPEN))
def test_exact_hits_equal_the_shifted_geometry(name):
    coords = {**RINGS, **OPEN}[name]
    got = _per_step(_cross(_set(_line("r", coords)), PAIRS), len(PAIRS))
    bad = [(s, g) for s, g in zip(PAIRS, got) if g != _exact_events(coords, s[:2], s[2:])]
    assert not bad, (len(bad), bad[:3])


@pytest.mark.parametrize("name", list(RINGS))
def test_ring_net_is_the_inside_difference(name):
    ring = RINGS[name]
    net = _net(_cross(_set(_line("r", ring)), PAIRS), len(PAIRS))
    wn = {p: _exact_winding(ring, p) for p in LATTICE}
    want = np.array([wn[s[2:]] - wn[s[:2]] for s in PAIRS])
    assert np.array_equal(net, want), int(np.sum(net != want))


def test_paths_along_the_edges_of_a_ring():
    ls = _set(_line("r", SQUARE))
    steps = [(-1, 0, 0, 0), (0, 0, -1, 0),         # onto a corner along an edge's line, and back
             (0, 0, 1, 0), (1, 0, .5, .5),          # along the south edge, then inside
             (.5, .5, 0, 1), (0, 1, -1, 1)]         # to a corner, then out along an edge's line
    ev = _cross(ls, steps)
    assert _net(ev, 6).tolist() == [1, -1, -1, 1, -1, 0]
    assert _per_step(ev, 6) == [[(3, 0)], [(3, 1)], [(1, 1)], [(1, 0)], [(2, 1)], []]


def test_reversed_step_reverses_the_events():
    for coords in list(RINGS.values()) + list(OPEN.values()):
        ls = _set(_line("r", coords))
        fwd = _per_step(_cross(ls, PAIRS), len(PAIRS))
        back = _per_step(_cross(ls, [(s[2], s[3], s[0], s[1]) for s in PAIRS]), len(PAIRS))
        assert fwd == [sorted((q, 1 - d) for q, d in e) for e in back]
    lines, (lon0, lat0, z0, lon1, lat1, z1, ok) = _random_case(1, n_steps=40000)
    ls = L.build_line_set(lines, max_piece_km=20.0)
    f = L.find_crossings(ls, lon0, lat0, z0, lon1, lat1, z1, ok)
    b = L.find_crossings(ls, lon1, lat1, z1, lon0, lat0, z0, ok)
    key = lambda e, flip: sorted(zip(e.particle.tolist(), e.piece.tolist(),
                                     (1 - e.step_direction if flip else e.step_direction).tolist()))
    assert f.particle.size > 2000 and key(f, False) == key(b, True)


def test_corner_tip_touch_counts_two_or_none():
    ev = _cross(_set(_line("r", SQUARE)), [(-.5, .5, .5, -.5), (.5, 1.5, 1.5, .5)])   # through (0,0); (1,1)
    assert _per_step(ev, 2) == [[(0, 1), (3, 0)], []]
    assert ev.frac.tolist() == [0.5, 0.5] and ev.piece.tolist() == [0, 3]             # equal frac: by piece


def test_point_on_a_line_counts_as_east_of_it():
    north = _set(MERID)                                       # west is its + side
    south = _set(_line("m", [(5.0, 6.0), (5.0, 4.0)]))        # west is its - side
    steps = [(4.875, 5.0, 5.0, 5.0), (5.0, 5.0, 4.875, 5.0),  # from the west onto the line, and back
             (5.125, 5.0, 5.0, 5.0), (5.0, 5.0, 5.125, 5.0),  # from the east onto the line, and back
             (5.0, 4.5, 5.0, 5.5)]                            # along the line
    for ls, d_in in ((north, 1), (south, 0)):
        ev = _cross(ls, steps)
        assert ev.particle.tolist() == [0, 1] and ev.frac.tolist() == [1.0, 0.0]
        assert np.signbit(ev.frac).tolist() == [False, False]
        assert ev.step_direction.tolist() == [d_in, 1 - d_in]
    zonal = _set(_line("z", [(4.0, 5.0), (6.0, 5.0)]))        # north is its + side: on the line = north
    ev = _cross(zonal, [(5.0, 4.875, 5.0, 5.0), (5.0, 5.0, 5.0, 4.875), (5.0, 5.125, 5.0, 5.0),
                        (5.0, 5.0, 5.0, 5.125), (4.5, 5.0, 5.5, 5.0)])
    assert ev.particle.tolist() == [0, 1] and ev.step_direction.tolist() == [0, 1]
    assert ev.frac.tolist() == [1.0, 0.0]


def test_step_from_a_corner_vertex():
    corner = [(0.0, -1.0), (0.0, 0.0), (1.0, 0.0)]     # north to (0, 0), then east: only the south-east
    ls = _set(_line("c", corner))                       # quadrant is the - side; the vertex counts as north-east
    steps = [(0, 0, .5, .5), (.5, .5, 0, 0), (0, 0, .5, -.5), (.5, -.5, 0, 0),
             (0, 0, -.5, -.5), (-.5, -.5, 0, 0), (0, 0, -.5, .5), (-.5, .5, 0, 0)]
    got = _per_step(_cross(ls, steps), 8)
    assert got == [_exact_events(corner, s[:2], s[2:]) for s in steps]
    assert got == [[], [], [(1, 1)], [(1, 0)], [(0, 0), (1, 1)], [(0, 1), (1, 0)], [], []]


def _rings_of_random_vertices(seed, n):
    """``n`` rings of 3 to 8 vertices, every second one near (0, 0) where floats are finest."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        k = int(rng.integers(3, 9))
        far = len(out) % 2 == 0
        cx, cy = ((rng.uniform(-150, 150), rng.uniform(-60, 60)) if far
                  else (rng.uniform(-2, 2), rng.uniform(-2, 2)))
        r = rng.uniform(0.2, 3)
        ang = np.sort(rng.uniform(0, 2 * np.pi, k))
        rad = r * rng.uniform(0.4, 1.0, k)
        v = [(float(cx + rad[i] * np.cos(ang[i])), float(cy + rad[i] * np.sin(ang[i]))) for i in range(k)]
        out.append(v + [v[0]])
    return rng, out


def _aimed_steps(rng, v, n):
    """Steps through or within rounding of the vertices of the ring ``v``: straight passes with
    both ends far away, steps onto and off a vertex, steps along a piece through its end; each
    also with every coordinate moved by up to two units in the last place."""
    def nudged(s):
        return tuple(float(c + rng.integers(-2, 3) * np.spacing(c)) for c in s)
    steps = []
    for i in range(len(v) - 1):
        (vx, vy), (wx, wy) = v[i], v[i + 1]
        for _ in range(n):
            th = rng.uniform(0, 2 * np.pi)
            l0, l1 = rng.uniform(0.3, 2), rng.uniform(0.3, 2)
            far0 = (vx - l0 * np.cos(th), vy - l0 * np.sin(th))
            far1 = (vx + l1 * np.cos(th), vy + l1 * np.sin(th))
            t0, t1 = rng.uniform(-0.6, 0.6), rng.uniform(0.4, 1.6)
            along0 = (vx + t0 * (wx - vx), vy + t0 * (wy - vy))
            along1 = (vx + t1 * (wx - vx), vy + t1 * (wy - vy))
            for s in ((*far0, *far1),                     # through the vertex
                      (*far0, vx, vy), (vx, vy, *far1),   # onto it, off it
                      (*along0, *along1),                 # along the piece that starts there
                      (*along0, wx, wy), (vx, vy, *along1)):
                steps += [tuple(float(c) for c in s), nudged(s), nudged(s)]
    return steps


@pytest.mark.parametrize("other_branch", [False, True])
def test_steps_at_vertices_and_along_pieces_within_rounding(other_branch):
    rng, rings = _rings_of_random_vertices(7, 24)
    total = events = 0
    for v in rings:
        steps = _aimed_steps(rng, v, 4)
        coords = v[:-1] + [(v[0][0] + 360.0, v[0][1])] if other_branch else v   # the closing vertex + 360
        ev = _cross(_set(_line("r", coords)), steps)
        got = _per_step(ev, len(steps))
        bad = [(s, g) for s, g in zip(steps, got) if g != _exact_events(v, s[:2], s[2:])]
        assert not bad, (len(bad), bad[:2])
        wn = [_exact_winding(v, s[2:]) - _exact_winding(v, s[:2]) for s in steps]
        assert _net(ev, len(steps)).tolist() == wn
        total += len(steps)
        events += ev.particle.size
    assert total > 8000 and events > 4000, (total, events)


def test_steps_aimed_at_the_vertices_of_a_densified_line():
    ls = _set(_line("d", [(10.0, 50.0), (10.7, 50.9), (11.9, 51.0)]), max_piece_km=5.0)
    assert ls.n_pieces == 40
    verts = list(zip(ls.lon_a.tolist(), ls.lat_a.tolist())) + [(float(ls.lon_b[-1]), float(ls.lat_b[-1]))]
    rng = np.random.default_rng(5)
    steps = []
    for q in range(1, ls.n_pieces):
        vx, vy = verts[q]
        for _ in range(20):
            th = rng.uniform(0, 2 * np.pi)
            s = (vx - 0.01 * np.cos(th), vy - 0.01 * np.sin(th), vx + 0.01 * np.cos(th), vy + 0.01 * np.sin(th))
            steps.append(tuple(float(c + rng.integers(-1, 2) * np.spacing(c)) for c in s))
    got = _per_step(_cross(ls, steps), len(steps))
    assert got == [_exact_events(verts, s[:2], s[2:]) for s in steps]
    assert sum(len(g) == 1 for g in got) > 0.8 * len(steps)


def test_antimeridian_ring_exact_hits():
    ring = [(179.0, 0.0), (-179.0, 0.0), (-179.0, 2.0), (179.0, 2.0), (179.0, 0.0)]
    pts = [(x - 360.0 if x >= 180.0 else x, -1.0 + 0.5 * j)
           for x in [178.0 + 0.5 * i for i in range(9)] for j in range(9)]
    steps = [(a[0], a[1], b[0], b[1]) for a in pts for b in pts if a != b]
    want = [_exact_events(ring, s[:2], s[2:]) for s in steps]
    wn = {p: _exact_winding(ring, p) for p in pts}
    rng = np.random.default_rng(3)
    moved = [(s[0] + 360.0 * rng.integers(-1, 2), s[1], s[2] + 360.0 * rng.integers(-1, 2), s[3])
             for s in steps]                                           # the ends in other longitude branches
    for coords in (ring, ring[:-1] + [(-181.0, 0.0)]):                 # the closing vertex in another branch
        ls = _set(_line("r", coords))
        assert ls.lon_e.tolist() == [-179.0, -179.0, 179.0, 179.0] and ls.turn_a.tolist() == [0, 1, 1, 0]
        assert ls.turn_e.tolist() == [1, 1, 0, 0]
        ev = _cross(ls, steps)
        assert _per_step(ev, len(steps)) == want
        assert _net(ev, len(steps)).tolist() == [wn[s[2:]] - wn[s[:2]] for s in steps]
        assert _per_step(_cross(ls, moved), len(steps)) == want


def test_python_fallback_agrees_on_exact_hits(monkeypatch):
    ls = _set(_line("r", RINGS["notch"]))
    steps = PAIRS[::7]
    ev = _cross(ls, steps)
    with monkeypatch.context() as m:
        for name in L._KERNELS:
            m.setattr(L, name, getattr(getattr(L, name), "py_func", getattr(L, name)))
        m.setattr(L, "wrap180", getattr(L.wrap180, "py_func", L.wrap180))
        ev_py = _cross(ls, steps)
    assert ev.particle.size > 100
    _assert_events_equal(ev, ev_py)


def _closure_steps(lon0):
    """Steps at the longitude ``lon0`` of a ring along 80 N and within rounding of it; the
    first nine cross the ring once."""
    west, east = float(np.nextafter(lon0, -400.0)), float(np.nextafter(lon0, 400.0))
    return [(lon0, 79.5, lon0, 80.5), (lon0, 80.5, lon0, 79.5), (east, 79.5, east, 80.5),
            (west, 79.5, west, 80.5), (lon0 - 0.5, 79.5, lon0 + 0.5, 80.5), (lon0 + 0.5, 79.5, lon0 - 0.5, 80.5),
            (lon0 + 360.0, 79.5, lon0 + 360.0, 80.5), (lon0 - 1e-14, 79.5, lon0 + 1e-14, 80.5),
            (lon0 + 1e-14, 79.5, lon0 - 1e-14, 80.5), (lon0, 80.0, lon0 + 1.0, 79.0), (lon0 - 1.0, 81.0, lon0, 80.0)]


@pytest.mark.parametrize("lon0, sense", [(17.3, 1), (12.7, 1), (152.2, 1), (152.3, 1), (179.3, 1), (200.3, 1),
                                         (-179.8, -1)])
@pytest.mark.parametrize("typed", ["first", "other_branch"])
def test_circumpolar_ring_closes_exactly(lon0, sense, typed):
    """A ring around the pole (eastward for ``sense`` +1, westward for -1), crossed at its
    closure longitude and within rounding of it: once.  ``float(lon0 + 360)`` is not
    ``lon0 + 360`` (1.07e-14 above for 17.3, as much below for 12.7, 5.7e-14 off beyond 152),
    so the closing vertex is the first vertex plus one turn, never a float sum."""
    closing = lon0 if typed == "first" else lon0 + sense * 360.0
    ring = [(lon0 + sense * 90.0 * k, 80.0) for k in range(4)] + [(closing, 80.0)]
    ls = _set(_line("c", ring), max_piece_km=1e5)
    assert ls.n_pieces == 4 and ls.turn_a.tolist() == [0, 0, 0, 0]
    assert ls.lon_e.tolist() == [lon0 + sense * 90.0, lon0 + sense * 180.0, lon0 + sense * 270.0, lon0]
    assert ls.turn_e.tolist() == [0, 0, 0, sense]
    steps = _closure_steps(lon0)
    ev = _cross(ls, steps)
    got = _per_step(ev, len(steps))
    assert got == [_exact_events(ring, s[:2], s[2:]) for s in steps]
    assert [len(g) for g in got[:9]] == [1] * 9
    assert _net(ev, len(steps)).tolist()[:9] == [sense * v for v in (1, -1, 1, 1, 1, 1, 1, 1, 1)]


@pytest.mark.parametrize("sense", [1, -1])
@pytest.mark.parametrize("max_piece_km", [1e5, 50.0])
def test_circumpolar_ring_written_in_one_branch(sense, max_piece_km):
    """A ring around the pole with every longitude in [-180, 180): the turn changes inside the
    ring, where it passes the antimeridian; also cut into pieces of 50 km."""
    lons = [100.3, -169.7, -79.7, 10.3] if sense > 0 else [-79.7, -169.7, 100.3, 10.3]
    ring = [(x, 80.0) for x in lons] + [(lons[0], 80.0)]
    ls = _set(_line("c", ring), max_piece_km=max_piece_km)
    if max_piece_km == 1e5:
        assert ls.turn_a.tolist() == ([0, 1, 1, 1] if sense > 0 else [0, 0, -1, -1])
        assert ls.turn_e.tolist() == ([1, 1, 1, 1] if sense > 0 else [0, -1, -1, -1])
        assert ls.lon_e.tolist() == lons[1:] + lons[:1]
    else:
        assert ls.n_pieces > 100 and ls.lon_e[-1] == lons[0]
        assert ls.turn_e[-1] - ls.turn_a[0] == sense
    verts = list(zip(ls.lon_a.tolist(), ls.lat_a.tolist())) + [(float(ls.lon_b[-1]), float(ls.lat_b[-1]))]
    assert len(_exact_pieces(verts)) == ls.n_pieces
    rng = np.random.default_rng(13)
    steps = []
    for x in lons + [float(v) for v in rng.choice(ls.lon_a, 12)]:
        x = float(wrap180(x))
        for dx in (0.0, float(np.spacing(x)), -float(np.spacing(x))):
            steps += [(x + dx, 79.5, x + dx, 80.5), (x + dx, 80.5, x - dx, 79.5)]
        steps += [(x - 0.3, 79.8, x + 0.4, 80.1), (x, 80.0, x + 0.2, 80.3), (x - 0.2, 79.9, x, 80.0)]
    ev = _cross(ls, steps)
    got = _per_step(ev, len(steps))
    assert got == [_exact_events(verts, s[:2], s[2:]) for s in steps]
    assert all(len(g) == 1 for g, s in zip(got, steps) if abs(s[3] - s[1]) == 1.0)


def test_repeated_vertex_on_another_branch():
    """A vertex written twice, the second time one turn away: no piece, and the pieces on both
    sides keep one frame.  Open and closed lines, the repeat inside the line and at its end;
    360.0 and 361.0 are exact copies, ``float(377.3)`` is 1.07e-14 off ``17.3 + 360``."""
    cases = {
        "open_end": ([(0.0, 0.0), (1.0, 0.0), (361.0, 0.0)], [0], [1.0], [0]),
        "open_inside": ([(0.0, 0.0), (1.0, 0.0), (361.0, 0.0), (362.0, 0.0)], [0, -1], [361.0, 362.0], [-1, -1]),
        "open_inside_decimal": ([(16.3, 0.0), (17.3, 0.0), (377.3, 0.0), (378.3, 0.0)], [0, -1],
                                [377.3, 378.3], [-1, -1]),
        "closed_end": ([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (360.0, 0.0)],
                       [0, 0, 0, 0], [1.0, 1.0, 0.0, 0.0], [0, 0, 0, 0]),
        "closed_inside": ([(0.0, 0.0), (1.0, 0.0), (361.0, 0.0), (361.0, 1.0), (360.0, 1.0), (360.0, 0.0)],
                          [0, -1, -1, -1], [361.0, 361.0, 360.0, 0.0], [-1, -1, -1, 0]),
    }
    for name, (coords, turn_a, lon_e, turn_e) in cases.items():
        ls = _set(_line("r", coords), max_piece_km=1e5)
        assert ls.turn_a.tolist() == turn_a and ls.lon_e.tolist() == lon_e and ls.turn_e.tolist() == turn_e, name
        x = coords[1][0]                                  # the longitude of the repeated vertex
        xs = [x - 0.5, x, float(np.nextafter(x, 400.0)), float(np.nextafter(x, -400.0)), x + 0.5,
              float(coords[2][0]) - 360.0]
        steps = [(v, -0.5, v, 0.5) for v in xs] + [(v, 0.5, v, -0.5) for v in xs]
        steps += [(x - 0.5, 0.0, x + 0.5, 0.0), (x + 0.5, 0.25, x - 0.5, -0.25), (x - 0.25, -0.5, x + 0.25, 1.5)]
        ev = _cross(ls, steps)
        got = _per_step(ev, len(steps))
        assert got == [_exact_events(coords, s[:2], s[2:]) for s in steps], name
        assert len(got[0]) == 1, name
        if name.startswith("closed"):
            assert _net(ev, len(steps)).tolist() == [_exact_winding(coords, s[2:]) - _exact_winding(coords, s[:2])
                                                     for s in steps], name


@pytest.mark.parametrize("coords, circle", [
    ([(-180.0, -60.0), (180.0, -60.0)], "[[-180, -60], [-60, -60], [60, -60], [180, -60]]"),
    ([(17.3, 5.0), (377.3, 5.0)], "[[17.3, 5], [137.3, 5], [257.3, 5], [377.3, 5]]"),       # 377.3 - 17.3 is not 360
])
def test_an_edge_round_the_earth_is_refused(coords, circle):
    """Its two vertices are one point, so it would count nothing; ``kelp info`` counts the
    pieces without a line set and refuses the same."""
    from kelp.statistics.config import _line_counts

    with pytest.raises(ValueError) as built:
        _set(_line("round", coords))
    with pytest.raises(ValueError) as counted:
        _line_counts({"inline": [{"name": "round", "coords": coords}]}, 5.0)
    text = str(built.value)
    assert text == str(counted.value)
    assert text.startswith("line 'round': the edge [") and circle in text


def test_a_piece_of_a_meridian_may_name_it_twice():
    """The meridian of 180 as -180 at one end: an edge along it, told as any long edge."""
    line = _line("dateline", [(-180.0, -0.25), (180.0, 0.25)])
    ev = _cross(_set(line), [(179.99, 0.0, -179.98, 0.0), (-179.98, 0.0, 179.99, 0.0), (10.0, 0.0, 10.03, 0.0)])
    assert _net(ev, 3).tolist() == _net(_cross(_set(_line("a", [(180.0, -0.25), (180.0, 0.25)])), [
        (179.99, 0.0, -179.98, 0.0), (-179.98, 0.0, 179.99, 0.0), (10.0, 0.0, 10.03, 0.0)]), 3).tolist()
    assert np.abs(_net(ev, 3)).tolist() == [1, 1, 0]
    assert "is taken over 0 degrees of longitude, through longitude 180" in L.short_way_text({"s": [line]})


def test_edges_taken_the_short_way_are_told_once():
    told = L.short_way_text
    plain = [_line("a", [(100.0, 0.0), (170.0, 0.0), (190.0, 0.0)]), _line("b", [(5.0, 4.0), (5.0, 4.0), (185.0, 4.0)])]
    assert told({"s": plain}) is None
    dense = _line("contour", [(179.0, 1.0), (-179.0, 2.0), (179.0, 3.0)])
    text = told({"s": [*plain, _line("w200", [(-100.0, -60.0), (100.0, -60.0)])], "t": [dense]})
    assert text.startswith("2 of 4 section lines have edges"), text
    assert ("line 'w200' of item 's', [-100, -60] -> [100, -60], is taken over 160 degrees of longitude, "
            "through longitude 180") in text
    assert "vertices between" in text and "[-100, -60] -> [-260, -60]" in text
    assert "item" not in told({"": [dense]})
    # one more turn inside a line: the vertex at 180 written twice, or a mistake
    assert "taken over 0 degrees" in told({"s": [_line("d", [(170.0, 5.0), (180.0, 5.0), (-180.0, 5.0), (-170.0, 5.0)])]})
    # 180 degrees written westward go east all the same
    assert "through longitude 180" in told({"s": [_line("h", [(90.0, 0.0), (-90.0, 0.0)])]})


def test_longitude_pairs_are_compared_exactly():
    """``lon + 360 * turn`` is never rounded: 0.01 + 360 is 9.1e-15 above ``float(360.01)``,
    17.3 + 360 is 1.07e-14 below ``float(377.3)``, 12.7 + 360 as much above ``float(372.7)``."""
    assert L._xsign(0.01, 1, 360.01, 0) == 1 and L._xsign(360.01, 0, 0.01, 1) == -1
    assert L._xsign(17.3, 1, 377.3, 0) == -1 and L._xsign(12.7, 1, 372.7, 0) == 1
    assert L._xsign(5.0, 1, 365.0, 0) == 0 and L._xsign(5.0, 0, 5.0, 0) == 0 and L._xsign(5.5, 0, 5.0, 0) == 1
    # a step of 9.1e-15 degrees due west off a vertex, written across two branches: the line turns
    # by one at 0.01, the step starts on that vertex and ends at float(360.01), just west of it
    coords = [(359.0, -1.0), (0.01, 0.0), (0.01, 1.0)]
    ls = _set(_line("t", coords), max_piece_km=1e5)
    assert ls.turn_a.tolist() == [0, 1] and ls.turn_e.tolist() == [1, 1]
    steps = [(0.01, 0.0, 360.01, 0.0), (360.01, 0.0, 0.01, 0.0)]
    got = _per_step(_cross(ls, steps), 2)
    assert got == [_exact_events(coords, s[:2], s[2:]) for s in steps]
    assert got == [[(1, 0)], [(1, 1)]]


def test_antimeridian_ring_with_decimal_vertices_closes_exactly():
    ring = [(179.3, 0.1), (-179.1, 0.2), (-178.7, 2.3), (179.6, 2.1), (179.3, 0.1)]
    ls = _set(_line("a", ring), max_piece_km=1e5)
    assert ls.turn_a.tolist() == [0, 1, 1, 0] and ls.turn_e.tolist() == [1, 1, 0, 0]
    assert ls.lon_e.tolist() == [-179.1, -178.7, 179.6, 179.3]
    rng = np.random.default_rng(9)
    steps = _aimed_steps(rng, ring, 40)
    steps += [(float(rng.uniform(178, 182)), float(rng.uniform(-1, 3)), float(rng.uniform(178, 182)),
               float(rng.uniform(-1, 3))) for _ in range(2000)]
    steps = [(s[0] - 360.0 if s[0] >= 180.0 else s[0], s[1], s[2] - 360.0 if s[2] >= 180.0 else s[2], s[3])
             for s in steps]
    ev = _cross(ls, steps)
    assert _per_step(ev, len(steps)) == [_exact_events(ring, s[:2], s[2:]) for s in steps]
    assert _net(ev, len(steps)).tolist() == [_exact_winding(ring, s[2:]) - _exact_winding(ring, s[:2])
                                             for s in steps]
    assert ev.particle.size > 1000


def test_orient_sign_is_exact():
    """Near-collinear triples (the third point computed on the line through the first two and
    moved by a few units in the last place), with whole turns on every longitude."""
    rng = np.random.default_rng(21)
    n = zero = 0
    for _ in range(4000):
        xa, ya, xb, yb = (float(v) for v in rng.uniform(-170, 170, 4))
        ta, tb, tp = (int(v) for v in rng.integers(-1, 2, 3))
        kind = rng.integers(0, 3)
        if kind == 0:                                   # round numbers: many exact zeros
            xa, ya, xb, yb = (float(round(v * 4) / 4) for v in (xa, ya, xb, yb))
        t = float(rng.integers(-8, 9)) / 4 if kind == 0 else rng.uniform(-2, 2)
        big_a, big_b = xa + 360.0 * ta, xb + 360.0 * tb
        xp = big_a + t * (big_b - big_a) - 360.0 * tp
        yp = ya + t * (yb - ya)
        if kind != 0:
            xp = float(xp + rng.integers(-3, 4) * np.spacing(xp))
            yp = float(yp + rng.integers(-3, 4) * np.spacing(yp))
        exact = _orient((Fraction(xa) + 360 * ta, Fraction(ya)), (Fraction(xb) + 360 * tb, Fraction(yb)),
                        (Fraction(xp) + 360 * tp, Fraction(yp)))
        want = (exact > 0) - (exact < 0)
        assert L._orient_sign(xa, ta, ya, xb, tb, yb, float(xp), tp, float(yp)) == want
        n += 1
        zero += want == 0
    assert n == 4000 and zero > 300


def test_frac_stays_in_the_step():
    assert L._frac(1.0, -3.0) == 0.25
    assert L._frac(0.0, 0.0) == 0.0                     # not finite
    assert L._frac(1.0, 2.0) == 0.0                     # below the step
    assert L._frac(-1.0, -0.5) == 1.0                   # beyond it
    f = L._frac(-0.0, 1.0)
    assert f == 0.0 and not np.signbit(f)


def _oracle_pieces(lines):
    from tests import _stats_oracle as O
    return O, O._Pieces([{"name": ln["name"], "coords": np.asarray(ln["coords"]).tolist(),
                          "segment_ids": (None if ln["segment_ids"] is None
                                          else np.asarray(ln["segment_ids"]).tolist())}
                         for ln in lines], 1e5)


def _rows(ev):
    return list(zip(ev.particle.tolist(), ev.piece.tolist(), ev.frac.tolist(), ev.step_direction.tolist(),
                    ev.lon.tolist(), ev.lat.tolist(), ev.z.tolist(), ev.ordinal.tolist()))


def _oracle_rows(fn, pieces, lon0, lat0, z0, lon1, lat1, z1, ok):
    return [(int(i), e["piece"], e["frac"], e["step_direction"], e["lon"], e["lat"], e["z"], e["ordinal"])
            for i in np.flatnonzero(ok)
            for e in fn(pieces, (lon0[i], lat0[i], z0[i]), (lon1[i], lat1[i], z1[i]))]


def test_events_away_from_exact_hits_equal_the_piece_parameter_rule():
    """4000 random steps over four lines (antimeridian, ring, pole): no end on a line, no vertex
    within rounding, so the rule and the ownership by the piece parameter give the same events,
    value for value."""
    lines, args = _random_case(11)
    O, pieces = _oracle_pieces(lines)
    got = _rows(L.find_crossings(L.build_line_set(lines, max_piece_km=1e5), *args))
    assert len(got) > 200
    assert got == _oracle_rows(O.step_crossings, pieces, *args)
    assert got == _oracle_rows(O.step_crossings_by_piece_parameter, pieces, *args)


@pytest.mark.parametrize("name", ["notch", "triangle", "spike"])
def test_oracle_rule_equals_the_kernel_on_exact_hits(name):
    coords = {**RINGS, **OPEN}[name]
    line = _line("r", coords)
    O, pieces = _oracle_pieces([line])
    a = np.asarray(PAIRS[::3], dtype=np.float64)
    z, ok = np.zeros(len(a)), np.ones(len(a), dtype=bool)
    args = (a[:, 0], a[:, 1], z, a[:, 2], a[:, 3], z, ok)
    got = _rows(L.find_crossings(_set(line, max_piece_km=1e5), *args))
    assert len(got) > 300 and got == _oracle_rows(O.step_crossings, pieces, *args)


@pytest.mark.parametrize("coords", [
    [(152.3, 80.0), (242.3, 80.0), (332.3, 80.0), (422.3, 80.0), (512.3, 80.0)],
    [(-179.8, 80.0), (-269.8, 80.0), (-359.8, 80.0), (-449.8, 80.0), (-539.8, 80.0)],
    [(152.0, 80.0), (153.0, 80.0), (513.0, 80.0)],
    [(152.0, 80.0), (153.0, 80.0), (513.0, 80.0), (514.0, 80.0)],
    [(152.0, 80.0), (153.0, 80.0), (153.0, 81.0), (152.0, 81.0), (152.0, 80.0), (512.0, 80.0)],
], ids=["ring_plus_360", "ring_minus_360", "repeat_at_the_end", "repeat_inside", "closed_repeat_at_the_end"])
def test_oracle_rule_equals_the_kernel_on_other_branches(coords):
    line = _line("r", coords)
    O, pieces = _oracle_pieces([line])
    x = coords[0][0]
    xs = [x, float(np.nextafter(x, 400.0)), float(np.nextafter(x, -400.0)), x + 0.5, x + 1.0, x + 1.5, x + 360.0]
    a = np.asarray([(v, 79.5, v, 81.5) for v in xs] + [(v, 81.5, v, 79.5) for v in xs]
                   + [(x - 0.5, 80.0, x + 2.5, 80.0), (x + 2.5, 80.5, x - 0.5, 80.5)], dtype=np.float64)
    z, ok = np.zeros(len(a)), np.ones(len(a), dtype=bool)
    args = (a[:, 0], a[:, 1], z, a[:, 2], a[:, 3], z, ok)
    got = _rows(L.find_crossings(_set(line, max_piece_km=1e5), *args))
    assert len(got) >= 8 and got == _oracle_rows(O.step_crossings, pieces, *args)
