"""Tests of ``kelp.statistics.face_walk``: the edge counts of a step's two ends,
the grid lines it crosses, their order, and the walk from the start cell to the
end cell one line at a time.

The file holds its own references: ``exact_faces`` (the same geometry in exact
rational arithmetic: the true crossing parameter of every line and the true
transverse coordinate at it) and ``net_inflow`` (inflow minus outflow of every
cell, written with slices).  Random steps never meet a grid corner, so the
step sets include steps aimed exactly through corners (a meridian, a parallel
and a depth edge at one parameter), the same moved by up to two units in the
last place, and ends on edges and on other longitude branches.
"""
from __future__ import annotations

import functools
import math
import warnings
from bisect import bisect_right
from fractions import Fraction

import numpy as np
import pytest

from kelp.statistics import face_walk as FW
from kelp.statistics.grids import DepthBins, LonLatGrid

DEPTH = np.array([0.0, 50.0, 200.0, 500.0, 1000.0])
EAST, NORTH, DOWN = 0, 1, 2
_NAMES = {EAST: "east", NORTH: "north", DOWN: "down"}


class _Grid:
    """A lon-lat grid and the numbers the references need."""

    def __init__(self, name, lon_edges, lat_edges):
        self.name = name
        self.grid = LonLatGrid(name, np.asarray(lon_edges, float), np.asarray(lat_edges, float))
        self.lon_edges = self.grid.lon_edges
        self.lat_edges = self.grid.lat_edges
        self.nlon = self.lon_edges.size - 1
        self.nlat = self.lat_edges.size - 1
        self.full = abs(float(self.lon_edges[-1] - self.lon_edges[0]) - 360.0) <= 1e-9 * 360.0
        self.M = self.nlon if self.full else self.nlon + 1


_GRID_EDGES = {
    "full_from_m180": (-180.0 + np.arange(361) * 1.0, -90.0 + np.arange(181) * 1.0),
    "full_from_0": (np.arange(361) * 1.0, -90.0 + np.arange(181) * 1.0),
    "region": (-10.0 + np.arange(21) * 2.0, 40.0 + np.arange(11) * 2.0),
}


@functools.lru_cache(maxsize=None)
def _grid(name):
    return _Grid(name, *_GRID_EDGES[name])


@pytest.fixture(params=sorted(_GRID_EDGES))
def grid(request):
    return _grid(request.param)


def _find(g, steps, down, eligible=None):
    lon0, lat0, z0, lon1, lat1, z1 = steps
    if eligible is None:
        eligible = np.ones(np.shape(lon0), dtype=bool)
    return FW.find_face_crossings(g.lon_edges, g.lat_edges, g.full, DEPTH if down else None,
                                  lon0, lat0, z0, lon1, lat1, z1, eligible)


def _arr(*v):
    return np.array(v, dtype=np.float64)


# ---------------------------------------------------------------------------
# Step sets
# ---------------------------------------------------------------------------

def _area(g):
    if g.full:
        return (-180.0, 180.0), (-89.5, 89.5)
    return (-25.0, 45.0), (35.0, 65.0)


def _branches(rng, lon):
    return lon + 360.0 * rng.integers(-1, 2, lon.shape)


def _random(rng, g, n, max_dlon, max_dlat):
    (xa, xb), (ya, yb) = _area(g)
    lon0 = rng.uniform(xa, xb, n)
    lat0 = rng.uniform(ya, yb, n)
    lon1 = lon0 + rng.uniform(-max_dlon, max_dlon, n)
    lat1 = np.clip(lat0 + rng.uniform(-max_dlat, max_dlat, n), -90.0, 90.0)
    z0 = rng.uniform(-20.0, 1100.0, n)
    z1 = z0 + rng.uniform(-300.0, 300.0, n)
    return _branches(rng, lon0), lat0, z0, _branches(rng, lon1), lat1, z1


def _tracks(rng, g, n_tracks=200, n_steps=60):
    (xa, xb), (ya, yb) = _area(g)
    lon = rng.uniform(xa, xb, (n_tracks, 1)) + np.cumsum(rng.uniform(-1.5, 1.5, (n_tracks, n_steps)), 1)
    lat = rng.uniform(ya, yb, (n_tracks, 1)) + np.cumsum(rng.uniform(-1.0, 1.0, (n_tracks, n_steps)), 1)
    lat = np.clip(lat, -89.9, 89.9)
    z = np.clip(rng.uniform(0, 1000, (n_tracks, 1))
                + np.cumsum(rng.uniform(-80, 80, (n_tracks, n_steps)), 1), -50.0, 1100.0)
    lon = _branches(rng, lon)
    return (lon[:, :-1].ravel(), lat[:, :-1].ravel(), z[:, :-1].ravel(),
            lon[:, 1:].ravel(), lat[:, 1:].ravel(), z[:, 1:].ravel())


def _corners(rng, g, n):
    """Steps through a corner (lon edge, lat edge, depth edge) at one parameter;
    every coordinate is a dyadic fraction, so the corner is met exactly."""
    lat_pool = g.lat_edges[1:-1] if g.full else g.lat_edges
    x = rng.choice(g.lon_edges, n)
    y = rng.choice(lat_pool, n)
    z = rng.choice(DEPTH, n)
    dx = rng.integers(-96, 97, n) / 32.0
    dy = rng.integers(-96, 97, n) / 32.0
    dz = rng.integers(-64, 65, n) * 4.0
    t = rng.choice([0.25, 0.5, 0.75], n)
    lon0, lon1 = x - t * dx, x + (1.0 - t) * dx
    lat0, lat1 = y - t * dy, y + (1.0 - t) * dy
    z0, z1 = z - t * dz, z + (1.0 - t) * dz
    return _branches(rng, lon0), lat0, z0, _branches(rng, lon1), lat1, z1


def _ulp_moved(rng, steps):
    out = []
    for a in steps:
        a = a.copy()
        k = rng.integers(-2, 3, a.shape)
        for _ in range(2):
            up = k > 0
            dn = k < 0
            a[up] = np.nextafter(a[up], np.inf)
            a[dn] = np.nextafter(a[dn], -np.inf)
            k = k - np.sign(k)
        out.append(a)
    return tuple(out)


def _on_edges(rng, g, n):
    """Ends on lon, lat and depth edges (each coordinate with probability 1/2),
    the other end near it, and the longitudes on other branches."""
    def pair(edges, width):
        i0 = rng.integers(0, edges.size, n)
        i1 = np.clip(i0 + rng.integers(-2, 3, n), 0, edges.size - 1)
        a = np.where(rng.uniform(size=n) < 0.5, edges[i0], edges[i0] + rng.uniform(-width, width, n))
        b = np.where(rng.uniform(size=n) < 0.5, edges[i1], edges[i1] + rng.uniform(-width, width, n))
        return a, b
    lat_pool = g.lat_edges[1:-1] if g.full else g.lat_edges
    lon0, lon1 = pair(g.lon_edges, 1.0)
    lat0, lat1 = pair(lat_pool, 1.0)
    z0, z1 = pair(DEPTH, 40.0)
    swap = rng.uniform(size=n) < 0.5
    for a, b in ((lon0, lon1), (lat0, lat1), (z0, z1)):
        a[swap], b[swap] = b[swap].copy(), a[swap].copy()
    return _branches(rng, lon0), lat0, z0, _branches(rng, lon1), lat1, z1


@functools.lru_cache(maxsize=None)
def _step_sets(name):
    g = _grid(name)
    rng = np.random.default_rng({"full_from_m180": 11, "full_from_0": 12, "region": 13}[name])
    corners = _corners(rng, g, 5000)
    return {
        "small": _random(rng, g, 20000, 3.0, 3.0),
        "large": _random(rng, g, 5000, 180.0, 20.0),
        "tracks": _tracks(rng, g),
        "corners": corners,
        "corners_ulp": _ulp_moved(rng, corners),
        "edges": _on_edges(rng, g, 5000),
    }


# ---------------------------------------------------------------------------
# References
# ---------------------------------------------------------------------------

def net_inflow(g, east, north, down):
    """Inflow minus outflow of every cell ``([depth,] lat, lon)``."""
    if g.full:     # the east face of the last column is edge 0
        net = east - np.concatenate([east[..., 1:], east[..., :1]], axis=-1)
    else:          # edges 0 ... nlon; the last one is the east face of the last column
        net = east[..., :-1] - east[..., 1:]
    net = net + north[..., :-1, :] - north[..., 1:, :]
    if down is not None:
        net = net + down[:-1] - down[1:]
    return net


def accumulate(g, ev, down):
    """Face arrays of the events, +-1 by sign; a crossing without a face to outside."""
    nd = DEPTH.size - 1 if down else 1
    east = np.zeros((nd, g.nlat, g.M), dtype=np.int64)
    north = np.zeros((nd, g.nlat + 1, g.nlon), dtype=np.int64)
    dn = np.zeros((DEPTH.size, g.nlat, g.nlon), dtype=np.int64) if down else None
    outside = np.zeros(3, dtype=np.int64)
    s = ev.sign.astype(np.int64)
    for fam, arr, plane in ((EAST, east, g.nlat * g.M), (NORTH, north, (g.nlat + 1) * g.nlon)):
        m = ev.family == fam
        ok = m & (ev.face >= 0) & (ev.walk_bin >= 0)
        np.add.at(arr.reshape(-1), ev.walk_bin[ok].astype(np.int64) * plane + ev.face[ok], s[ok])
        outside[fam] += np.count_nonzero(m & ~ok)
    m = ev.family == DOWN
    if down:
        ok = m & (ev.face >= 0)
        np.add.at(dn.reshape(-1), ev.face[ok], s[ok])
        outside[DOWN] += np.count_nonzero(m & ~ok)
    else:
        assert not m.any()
    return east, north, dn, outside


def content_change(g, steps, down):
    """Step ends minus step starts of every cell (cells by ``end_cells``)."""
    lon0, lat0, z0, lon1, lat1, z1 = steps
    de = DEPTH if down else None
    nd = DEPTH.size - 1 if down else 1
    out = np.zeros((nd, g.nlat, g.nlon), dtype=np.int64)
    for lon, lat, z, w in ((lon0, lat0, z0, -1), (lon1, lat1, z1, 1)):
        i, j, d = FW.end_cells(g.lon_edges, g.lat_edges, g.full, de, lon, lat, z)
        ok = (i >= 0) & (j >= 0) & (d >= 0)
        np.add.at(out, (d[ok], j[ok], i[ok]), w)
    return out


def exact_faces(g, p0, p1, down):
    """The events of one step from exact geometry.

    Returns ``(events, generic, counts_agree)``: events as ``(family, face,
    walk_bin, sign)`` in the order of the exact crossing parameter; ``generic``
    is False when two lines share a parameter or a transverse coordinate lies
    exactly on an edge; ``counts_agree`` when the exact edge counts of the ends
    equal the floating-point ones.
    """
    F = Fraction
    lon0, lat0, z0 = p0
    lon1, lat1, z1 = p1
    dlon = math.fmod(lon1 - lon0, 360.0)
    dlon = dlon - 360.0 if dlon > 180.0 else (dlon + 360.0 if dlon <= -180.0 else dlon)
    n = int(np.rint((dlon - (lon1 - lon0)) / 360.0))
    x0, x1 = F(lon0), F(lon1) + 360 * n
    y0, y1 = F(lat0), F(lat1)
    w0, w1 = F(z0), F(z1)
    fx = [F(float(e)) for e in g.lon_edges]
    fy = [F(float(e)) for e in g.lat_edges]
    fz = [F(float(e)) for e in DEPTH]
    e0 = fx[0]

    def xcount(x):
        k = (x - e0) // 360
        c = bisect_right(fx, x - 360 * k)
        if g.full and c > g.nlon:
            c = g.nlon
        return c + g.M * int(k)

    def on_lon_edge(x):
        k = (x - e0) // 360
        xs = x - 360 * k
        i = bisect_right(fx, xs)
        return i > 0 and fx[i - 1] == xs

    def column(c):
        col = (c - 1) % g.M
        return col if col < g.nlon else -1

    def row(y):
        r = bisect_right(fy, y)
        return r - 1 if 1 <= r <= g.nlat else -1

    def dbin_of_count(d):
        return d - 1 if 1 <= d <= DEPTH.size - 1 else -1

    lines = []
    ca, cb = xcount(x0), xcount(x1)
    for ell in range(min(ca, cb), max(ca, cb)):
        q, m = divmod(ell, g.M)
        lines.append(((fx[m] + 360 * q - x0) / (x1 - x0), EAST, ell, 1 if cb > ca else -1))
    ra, rb = bisect_right(fy, y0), bisect_right(fy, y1)
    for ell in range(min(ra, rb), max(ra, rb)):
        lines.append(((fy[ell] - y0) / (y1 - y0), NORTH, ell, 1 if rb > ra else -1))
    if down:
        da, db = bisect_right(fz, w0), bisect_right(fz, w1)
        for ell in range(min(da, db), max(da, db)):
            lines.append(((fz[ell] - w0) / (w1 - w0), DOWN, ell, 1 if db > da else -1))
    generic = len({t for t, *_ in lines}) == len(lines)
    lines.sort(key=lambda r: (r[0], r[1], r[2]))
    out = []
    for t, fam, ell, sign in lines:
        x, y, w = x0 + t * (x1 - x0), y0 + t * (y1 - y0), w0 + t * (w1 - w0)
        if fam != EAST and on_lon_edge(x):
            generic = False
        if fam != NORTH and y in fy:
            generic = False
        if down and fam != DOWN and w in fz:
            generic = False
        j = row(y)
        i = column(xcount(x))
        d = dbin_of_count(bisect_right(fz, w)) if down else 0
        if fam == EAST:
            out.append((EAST, j * g.M + ell % g.M if j >= 0 else -1, d, sign))
        elif fam == NORTH:
            out.append((NORTH, ell * g.nlon + i if i >= 0 else -1, d, sign))
        else:
            before = ell if sign > 0 else ell + 1          # the depth count before the edge
            face = (ell * g.nlat + j) * g.nlon + i if (i >= 0 and j >= 0) else -1
            out.append((DOWN, face, dbin_of_count(before), sign))
    counts_agree = (ca == _float_lon_count(g, lon0)
                    and cb == _float_lon_count(g, lon1) + g.M * n)
    return out, generic, counts_agree


def _float_lon_count(g, lon):
    """The floating-point longitude count of one end (lines at or below it,
    unbounded over the turns), the arithmetic of ``LonLatGrid.cell_of``."""
    e0 = float(g.lon_edges[0])
    k = math.floor((lon - e0) / 360.0)
    lon_s = lon - 360.0 * k
    if lon_s < e0:
        lon_s += 360.0
        k -= 1
    c = int(np.searchsorted(g.lon_edges, lon_s, side="right"))
    if g.full and c > g.nlon:
        c = g.nlon
    return c + g.M * k


def _events_of(ev, p):
    sel = ev.particle == p
    return list(zip(ev.family[sel].tolist(), ev.face[sel].tolist(), ev.walk_bin[sel].tolist(),
                    ev.sign[sel].tolist()))


# ---------------------------------------------------------------------------
# End cells
# ---------------------------------------------------------------------------

def test_full_turn_property():
    assert _grid("full_from_m180").grid.full_turn is True
    assert _grid("full_from_0").grid.full_turn is True
    assert _grid("region").grid.full_turn is False


def test_end_cells_are_cell_of_and_depth_index(grid):
    g = grid
    lon = [np.array([np.nan, np.inf, -np.inf, 5.0, 5.0, np.nan, 5.0])]
    lat = [np.array([45.0, 45.0, 45.0, np.nan, np.inf, np.nan, -np.inf])]
    z = [np.array([25.0, np.nan, np.inf, -np.inf, 25.0, 25.0, 25.0])]
    for steps in _step_sets(g.name).values():
        lon += [steps[0], steps[3]]
        lat += [steps[1], steps[4]]
        z += [steps[2], steps[5]]
    lon, lat, z = np.concatenate(lon), np.concatenate(lat), np.concatenate(z)
    i, j, d = FW.end_cells(g.lon_edges, g.lat_edges, g.full, DEPTH, lon, lat, z)
    for a in (i, j, d):
        assert a.dtype == np.int32 and a.shape == lon.shape
    cell = np.where((i >= 0) & (j >= 0), j.astype(np.int64) * g.nlon + i, -1)
    ref = g.grid.cell_of(lon, lat)
    bad = np.flatnonzero(cell != ref)
    assert bad.size == 0, (f"{bad.size} ends differ from cell_of, e.g. lon {lon[bad[:3]]!r} "
                           f"lat {lat[bad[:3]]!r}: {cell[bad[:3]]} vs {ref[bad[:3]]}")
    assert np.all(i[~np.isfinite(lon)] == -1) and np.all(j[~np.isfinite(lat)] == -1)
    dref = DepthBins("d", DEPTH).index(z)
    bad = np.flatnonzero(d != dref)
    assert bad.size == 0, f"{bad.size} depth bins differ from DepthBins.index, e.g. z {z[bad[:3]]!r}"
    _, _, d0 = FW.end_cells(g.lon_edges, g.lat_edges, g.full, None, lon, lat, None)
    assert np.all(d0 == 0)


# ---------------------------------------------------------------------------
# The cell identity and the exact faces
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("down", [False, True])
def test_cell_identity_on_every_step_set(grid, down):
    g = grid
    failures = []
    for name, steps in _step_sets(g.name).items():
        ev = _find(g, steps, down)
        east, north, dn, _outside = accumulate(g, ev, down)
        diff = net_inflow(g, east, north, dn) - content_change(g, steps, down)
        if np.any(diff):
            failures.append(f"{name}: {np.count_nonzero(diff)} cells differ")
    assert not failures, "; ".join(failures)


@pytest.mark.parametrize("down", [False, True])
def test_generic_steps_cross_the_exact_faces(grid, down):
    g = grid
    sets = _step_sets(g.name)
    # random sets only: within a few units in the last place of a corner the rounded
    # frac may order two lines differently from the exact parameter (the cell
    # identity holds there all the same and is pinned by its own test)
    picks = [("small", 700), ("large", 400), ("tracks", 400)]
    compared = 0
    mismatches = []
    for name, k in picks:
        steps = tuple(a[:k] for a in sets[name])
        ev = _find(g, steps, down)
        for p in range(k):
            p0 = (steps[0][p], steps[1][p], steps[2][p])
            p1 = (steps[3][p], steps[4][p], steps[5][p])
            ref, generic, agree = exact_faces(g, p0, p1, down)
            if not (generic and agree):
                continue
            compared += 1
            got = _events_of(ev, p)
            if got != ref:
                mismatches.append((name, p, got, ref))
    assert compared > 1000
    assert not mismatches, f"{len(mismatches)} of {compared} generic steps differ, first {mismatches[0]}"


# ---------------------------------------------------------------------------
# Hand cases
# ---------------------------------------------------------------------------

def _hand_grid():
    return _Grid("hand", np.arange(361) * 1.0, -90.0 + np.arange(181) * 1.0)


def _decode(g, ev):
    out = []
    for fam, face, wb, s in zip(ev.family.tolist(), ev.face.tolist(), ev.walk_bin.tolist(),
                                ev.sign.tolist()):
        if fam == EAST:
            j, m = divmod(face, g.M)
            out.append(("east", m, j, wb, s))
        elif fam == NORTH:
            ell, i = divmod(face, g.nlon)
            out.append(("north", ell, i, wb, s))
        else:
            ell, rem = divmod(face, g.nlat * g.nlon)
            j, i = divmod(rem, g.nlon)
            out.append(("down", ell, j, i, s))
    return out


def _one(g, p0, p1, depth_edges=None):
    z0 = _arr(p0[2]) if len(p0) > 2 else None
    z1 = _arr(p1[2]) if len(p1) > 2 else None
    return FW.find_face_crossings(g.lon_edges, g.lat_edges, g.full, depth_edges, _arr(p0[0]),
                                  _arr(p0[1]), z0, _arr(p1[0]), _arr(p1[1]), z1,
                                  np.ones(1, dtype=bool))


def test_diagonal_step_whose_faces_are_known():
    g = _hand_grid()
    ev = _one(g, (0.5, 0.25), (1.25, 1.5))
    # the parallel 1.0 at frac 0.6 in column 0, then the meridian 1.0 at frac 2/3 in row 91
    assert _decode(g, ev) == [("north", 91, 0, 0, 1), ("east", 1, 91, 0, 1)]
    assert ev.frac.tolist() == pytest.approx([0.6, 2.0 / 3.0], abs=1e-15)


def test_step_through_a_corner_takes_longitude_first():
    g = _hand_grid()
    ev = _one(g, (0.5, 0.5), (1.5, 1.5))
    assert _decode(g, ev) == [("east", 1, 90, 0, 1), ("north", 91, 1, 0, 1)]
    assert ev.frac.tolist() == [0.5, 0.5]
    ev = _one(g, (1.5, 1.5), (0.5, 0.5))
    assert _decode(g, ev) == [("east", 1, 91, 0, -1), ("north", 91, 0, 0, -1)]


def test_three_lines_at_one_frac_go_east_north_down():
    g = _hand_grid()
    de = _arr(0.0, 50.0, 100.0)
    ev = _one(g, (0.5, 0.5, 25.0), (1.5, 1.5, 75.0), de)
    assert ev.frac.tolist() == [0.5, 0.5, 0.5]
    assert _decode(g, ev) == [("east", 1, 90, 0, 1), ("north", 91, 1, 0, 1), ("down", 1, 91, 1, 1)]
    ev = _one(g, (1.5, 1.5, 75.0), (0.5, 0.5, 25.0), de)
    assert _decode(g, ev) == [("east", 1, 91, 1, -1), ("north", 91, 0, 1, -1), ("down", 1, 90, 0, -1)]


def test_step_across_the_seam_crosses_edge_0_once():
    g = _grid("full_from_m180")
    for p0, p1, sign in (((179.5, 10.5), (-179.5, 10.5), 1), ((-179.5, 10.5), (179.5, 10.5), -1)):
        ev = _one(g, p0, p1)
        assert _decode(g, ev) == [("east", 0, 100, 0, sign)]
        assert ev.frac.tolist() == [0.5]


def test_grid_seam_and_state_fold_are_independent():
    g = _grid("full_from_0")
    cases = [((-0.5, 10.5), (0.5, 10.5), 0, 1), ((0.5, 10.5), (-0.5, 10.5), 0, -1),
             ((359.5, 10.5), (0.5, 10.5), 0, 1), ((179.5, 10.5), (-179.5, 10.5), 180, 1),
             ((-179.5, 10.5), (179.5, 10.5), 180, -1), ((180.5, 10.5), (179.5, 10.5), 180, -1)]
    for p0, p1, edge, sign in cases:
        ev = _one(g, p0, p1)
        assert _decode(g, ev) == [("east", edge, 100, 0, sign)], (p0, p1)
        assert ev.frac.tolist() == [0.5]


def test_regional_axis_counts_in_the_lifted_chart():
    g = _grid("region")
    ev = _one(g, (-11.0, 45.0), (-9.0, 45.0))
    assert _decode(g, ev) == [("east", 0, 2, 0, 1)]
    assert ev.frac.tolist() == [0.5]
    assert _one(g, (100.0, 45.0), (-170.0, 45.0)).family.size == 0
    ev = _one(g, (31.0, 45.0), (-11.0, 45.0))
    assert _decode(g, ev) == [("east", m, 2, 0, -1) for m in range(20, -1, -1)]
    # the same on other branches
    ev2 = _one(g, (31.0 - 360.0, 45.0), (-11.0 + 720.0, 45.0))
    assert _decode(g, ev2) == _decode(g, ev)


def test_vertical_only_and_zero_length_steps():
    g = _grid("full_from_m180")
    ev = _one(g, (5.5, 5.5, 25.0), (5.5, 5.5, 600.0), DEPTH)
    assert ev.family.tolist() == [DOWN, DOWN, DOWN]
    assert _decode(g, ev) == [("down", k, 95, 185, 1) for k in (1, 2, 3)]
    assert ev.frac.tolist() == pytest.approx([25 / 575, 175 / 575, 475 / 575], abs=1e-15)
    assert _one(g, (5.5, 5.5, 25.0), (5.5, 5.5, 600.0)).family.size == 0
    assert _one(g, (5.5, 5.5, 25.0), (5.5, 5.5, 25.0), DEPTH).family.size == 0
    lon0 = float(np.nextafter(1.0, 0.0))
    # lon0 one unit in the last place below the edge 1.0; lon0 +- 360 round onto 1.0 +- 360
    for lon1, sign in ((lon0 + 360.0, 1), (lon0 - 360.0, 1)):
        i, _, _ = FW.end_cells(g.lon_edges, g.lat_edges, True, None, _arr(lon0, lon1),
                               _arr(5.5, 5.5), None)
        steps = (_arr(lon0), _arr(5.5), _arr(25.0), _arr(lon1), _arr(5.5), _arr(25.0))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ev = _find(g, steps, True)
            with pytest.MonkeyPatch.context() as m:
                _python_fallback(m)
                ev_py = _find(g, steps, True)
        assert i[1] == i[0] + 1        # the two ends are in neighbouring columns
        assert _decode(g, ev) == [("east", 181, 95, 0, sign)]
        assert ev.frac.tolist() == [0.0] and np.all(np.isfinite(ev.frac))
        _assert_events_equal(ev, ev_py)
        east, north, dn, _ = accumulate(g, ev, True)
        assert np.array_equal(net_inflow(g, east, north, dn), content_change(g, steps, True))


def test_transverse_index_outside_the_grid_gives_no_face():
    g = _grid("region")
    ev = _one(g, (1.0, 61.0), (3.0, 61.0))
    assert ev.family.tolist() == [EAST] and ev.face.tolist() == [-1] and ev.sign.tolist() == [1]
    # outside first (no face), then the walk goes on into the grid
    ev = _one(g, (1.5, 61.0), (3.5, 58.0))
    assert ev.family.tolist() == [EAST, NORTH]
    assert ev.face.tolist() == [-1, 10 * g.nlon + 6]
    assert ev.sign.tolist() == [1, -1]
    # a parallel crossed in the pseudo-column east of the grid
    ev = _one(g, (35.0, 59.0), (35.0, 61.0))
    assert ev.family.tolist() == [NORTH] and ev.face.tolist() == [-1]
    # a depth edge crossed outside the grid
    ev = _one(g, (35.0, 50.0, 25.0), (35.0, 50.0, 75.0), DEPTH)
    assert ev.family.tolist() == [DOWN] and ev.face.tolist() == [-1]


def test_not_eligible_and_not_finite_give_no_event():
    g = _grid("full_from_m180")
    base = [_arr(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5), _arr(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
            _arr(25.0, 25.0, 25.0, 25.0, 25.0, 25.0, 25.0),
            _arr(2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5), _arr(2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5),
            _arr(75.0, 75.0, 75.0, 75.0, 75.0, 75.0, 75.0)]
    base[0][1] = np.nan
    base[1][2] = np.inf
    base[3][3] = -np.inf
    base[4][4] = np.nan
    base[2][5] = np.nan
    base[5][6] = np.inf
    eligible = np.array([False, True, True, True, True, True, True])
    ev = _find(g, tuple(base), True, eligible)
    for f, dt in (("particle", np.int64), ("family", np.int8), ("face", np.int64),
                  ("walk_bin", np.int32), ("sign", np.int8), ("frac", np.float64)):
        a = getattr(ev, f)
        assert a.dtype == dt and a.shape == (0,), f
    # without depth edges the depths do not matter
    ev = _find(g, tuple(base), False, eligible)
    assert sorted(set(ev.particle.tolist())) == [5, 6]
    assert np.sum(eligible[ev.particle]) == ev.particle.size


def _assert_events_equal(a, b):
    for f in ("particle", "family", "face", "walk_bin", "sign", "frac"):
        x, y = getattr(a, f), getattr(b, f)
        assert x.dtype == y.dtype and np.array_equal(x, y), f


def test_events_do_not_depend_on_the_thread_count_or_the_batch():
    """One batch of 6,000 short steps, 2,000 steps within two units in the
    last place of a grid corner and 2,000 long steps (up to 180 degrees of
    longitude), interleaved (short, short, short, near-corner, long) so that
    every thread's share of the batch holds all three kinds: the same events
    at one and at several threads, and every spot-checked particle's events
    equal to those of a batch of that particle alone (short, near-corner and
    long ones)."""
    import numba
    g = _grid("full_from_m180")
    sets = _step_sets(g.name)
    kind = np.tile(np.array([0, 0, 0, 1, 2]), 2000)
    steps = []
    for a, b, c in zip(sets["small"], sets["corners_ulp"], sets["large"]):
        x = np.empty(10000)
        x[kind == 0], x[kind == 1], x[kind == 2] = a[:6000], b[:2000], c[:2000]
        steps.append(x)
    steps = tuple(steps)
    before = numba.get_num_threads()
    res = []
    try:
        for threads in (1, min(8, numba.config.NUMBA_NUM_THREADS)):
            numba.set_num_threads(threads)
            res.append(_find(g, steps, True))
    finally:
        numba.set_num_threads(before)
    _assert_events_equal(res[0], res[1])
    ev = res[0]
    # the near-corner and long groups are in the batch and do what they are for
    n_ev = np.bincount(ev.particle, minlength=10000)
    assert n_ev[kind == 2].max() > 100 and n_ev[kind == 0].max() < 20
    corner = kind[ev.particle] == 1
    tied = np.diff(ev.frac[corner]) == 0.0
    same_p = np.diff(ev.particle[corner]) == 0
    assert np.count_nonzero(tied & same_p) > 100
    for p in (0, 1, 4321, 9997, 3, 6788, 9998, 4, 9004, 9999):
        one = _find(g, tuple(a[p:p + 1] for a in steps), True)
        sel = ev.particle == p
        assert one.particle.tolist() == [0] * int(sel.sum())
        for f in ("family", "face", "walk_bin", "sign", "frac"):
            assert np.array_equal(getattr(one, f), getattr(ev, f)[sel]), f


def _python_fallback(m):
    for name in FW._KERNELS:
        m.setattr(FW, name, getattr(getattr(FW, name), "py_func", getattr(FW, name)))
    m.setattr(FW, "wrap180", getattr(FW.wrap180, "py_func", FW.wrap180))


@pytest.mark.parametrize("down", [False, True])
def test_compiled_kernel_equals_the_python_fallback(down):
    for name in sorted(_GRID_EDGES):
        g = _grid(name)
        steps = tuple(a[:1500] for a in _step_sets(name)["corners_ulp"])
        ev = _find(g, steps, down)
        i, j, d = FW.end_cells(g.lon_edges, g.lat_edges, g.full, DEPTH, steps[0], steps[1],
                               steps[2])
        with pytest.MonkeyPatch.context() as m:
            _python_fallback(m)
            ev_py = _find(g, steps, down)
            i_py, j_py, d_py = FW.end_cells(g.lon_edges, g.lat_edges, g.full, DEPTH, steps[0],
                                            steps[1], steps[2])
        assert ev.particle.size > 1000
        _assert_events_equal(ev, ev_py)
        for a, b in ((i, i_py), (j, j_py), (d, d_py)):
            assert np.array_equal(a, b)
