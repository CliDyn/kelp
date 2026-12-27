"""Sampling of auxiliary-stream fields on a HEALPix grid of any ``nside``.

The value at a point comes from the four pixel centres around it: the two rings
of centres north and south of the point, and in each ring the two centres west
and east of it, linear in longitude within a ring and then linear in colatitude
between the rings.  Everything here follows from the pixel geometry of Gorski
et al. (2005), The Astrophysical Journal 622, 759-771, section 5 and figure 4.

**The rings.**  A grid of ``nside = N`` has the rings ``1 .. 4N - 1``, counted
from the north.  With ``k`` the number of a ring counted from the nearer pole
and ``θ`` the colatitude from that pole:

- the polar caps, ``k <= N`` (``|sin(lat)| >= 2/3``): ``cos θ_k = 1 - k²/(3N²)``,
  that is ``sin(θ_k / 2) = k / (N·√6)``, the form used here, which keeps its
  digits at the pole; ``4k`` centres;
- the belt between them: ``cos θ_k = 4/3 - 2k/(3N)``; ``4N`` centres.

The first centre of a ring lies half a spacing east of the Greenwich meridian in
the caps and in every second ring of the belt (``k - N`` even), else on it.  The
grid is symmetric about the equator, so a southern point is placed by its
colatitude from the south pole.

**Poleward of the first ring** the value goes linearly in ``θ`` from the ring's
own value at that longitude to the mean of its four centres, the value of the pole.

**A vector** has east and north components, and near a pole the east of one
centre is not the east of the next: a uniform wind across the pole has four
different pairs of components on the first ring, whose mean is no wind at all.
In the caps the components of every centre are therefore turned to the meridian
of the point before they are averaged, by the angle ``(λ_centre - λ)·sin(lat)``.
In the belt they are averaged as they are.

**A value is missing** (``ok = 0``, value 0) where one of the four pixels is not
finite or not in the file (a regional extract), whatever its weight, as on a
latitude-longitude grid (:mod:`kelp.numerics.stream_sampling`).

**The stores.**  ``nest`` and ``index`` say where a pixel is in a record: a RING
store holds pixel ``p`` at ``p``; a NEST store at its NEST number
(:func:`_ring_to_nest_point`); a regional extract at the position of the NEST
number in the increasing ``index`` (empty: every pixel is there).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from kelp.numerics.stream_sampling import _D2R, _last_le, _rotate_vector_point, _unrotate_point

__all__ = ["healpix_locate", "sample_healpix_stage", "sample_healpix_vector_stage"]

_SQRT6 = math.sqrt(6.0)


@njit(cache=True)
def _ring_colatitude(k, nside):
    """The colatitude (rad, from the nearer pole) of the ring ``k`` counted from that pole."""
    if k <= nside:
        return 2.0 * math.asin(k / (nside * _SQRT6))
    return math.acos(4.0 / 3.0 - 2.0 * k / (3.0 * nside))


@njit(cache=True)
def _ring_place(k, nside, turn):
    """``(west, east, w)`` of a point in the ring ``k`` counted from the nearer pole: the
    centres west and east of it (0-based within the ring) and the weight of the eastern one;
    ``turn`` is the longitude of the point in turns, in ``[0, 1]``."""
    n = 4 * min(k, nside)
    first = 0.5 if (k < nside or (k - nside) % 2 == 0) else 0.0
    x = turn * n - first
    floor = math.floor(x)
    west = int(floor)
    w = x - floor
    if west < 0:
        west += n
    elif west >= n:
        west -= n
    return west, (west + 1 if west + 1 < n else 0), w


@njit(cache=True)
def _ring_corners_point(lon, lat, nside):
    """The four pixel centres around a point.

    Returns
    -------
    (ring, place, weight, turn)
        Four numbers each: the ring (``1 .. 4·nside - 1`` from the north), the
        place in it (0-based, eastward), the weight, and the angle (rad) by
        which a vector of that centre is turned to the meridian of the point
        (0 between the polar caps).  Poleward of the first ring the four are the
        centres of that ring.
    """
    turn = (lon if 0.0 <= lon < 360.0 else lon % 360.0) / 360.0
    theta = (90.0 - abs(lat)) * _D2R
    z = math.sin(abs(lat) * _D2R)
    # the ring poleward of the point (0: none)
    if z > 2.0 / 3.0:
        k = int(nside * _SQRT6 * math.sin(0.5 * theta))
    else:
        k = int(nside * (2.0 - 1.5 * z))
    south = lat < 0.0
    slope = -z if south else z
    first = 4 * nside - 1 if south else 1
    if k == 0:
        west, east, w = _ring_place(1, nside, turn)
        polar = theta / _ring_colatitude(1, nside)
        mean = 0.25 * (1.0 - polar)
        quarter = 0.5 * math.pi * slope
        return ((first, first, first, first),
                (west, east, (west + 2) % 4, (west + 3) % 4),
                (polar * (1.0 - w) + mean, polar * w + mean, mean, mean),
                (-w * quarter, (1.0 - w) * quarter, (2.0 - w) * quarter, -(1.0 + w) * quarter))
    west0, east0, w0 = _ring_place(k, nside, turn)
    west1, east1, w1 = _ring_place(k + 1, nside, turn)
    theta0 = _ring_colatitude(k, nside)
    v = min(max((theta - theta0) / (_ring_colatitude(k + 1, nside) - theta0), 0.0), 1.0)
    if k < nside:
        gap0 = 0.5 * math.pi / k * slope
        gap1 = 0.5 * math.pi / (k + 1) * slope
        turns = (-w0 * gap0, (1.0 - w0) * gap0, -w1 * gap1, (1.0 - w1) * gap1)
    else:
        turns = (0.0, 0.0, 0.0, 0.0)
    ring0 = 4 * nside - k if south else k
    ring1 = ring0 - 1 if south else ring0 + 1
    return ((ring0, ring0, ring1, ring1), (west0, east0, west1, east1),
            ((1.0 - v) * (1.0 - w0), (1.0 - v) * w0, v * (1.0 - w1), v * w1), turns)


@njit(cache=True)
def _ring_start(ring, nside):
    """The RING number of the first pixel of a ring: ``4k`` pixels in the ring ``k`` of a cap,
    ``4·nside`` in every ring between."""
    if ring < nside:
        return 2 * ring * (ring - 1)
    if ring <= 3 * nside:
        return 2 * nside * (nside - 1) + 4 * nside * (ring - nside)
    k = 4 * nside - ring
    return 12 * nside * nside - 2 * k * (k + 1)


@njit(cache=True)
def _spread_bits(v):
    """The bits of ``v`` (below 2**32) on the even bits."""
    v = (v | (v << 16)) & 0x0000FFFF0000FFFF
    v = (v | (v << 8)) & 0x00FF00FF00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0F
    v = (v | (v << 2)) & 0x3333333333333333
    return (v | (v << 1)) & 0x5555555555555555


@njit(cache=True)
def _ring_to_nest_point(ring, place, nside):
    """The NEST number of the pixel ``place`` (0-based) of ``ring``; ``nside`` a power of 2.

    The twelve base pixels lie in three rows of four; within one, ``x`` counts the
    pixels to the north-east and ``y`` to the north-west from its southern corner, and
    the NEST number interleaves their bits (``x`` on the even ones).  In a cap a
    quarter of a ring belongs to one base pixel.  In the belt the ascending and the
    descending diagonals of pixels are counted around the sphere: their quotients by
    ``nside`` name the base pixel, their remainders are ``x`` and ``y``.
    """
    if ring < nside:
        face, p = place // ring, place % ring
        x = nside - ring + p
        y = nside - 1 - p
    elif ring > 3 * nside:
        k = 4 * nside - ring
        face, x = place // k, place % k
        y = k - 1 - x
        face += 8
    else:
        # the longitude in half spacings, and the two diagonals through the centre
        half = 2 * place + (1 if (ring - nside) % 2 == 0 else 0)
        up = (half - ring - 1 + nside) // 2
        down = (half + ring - 1 + nside) // 2
        x = up & (nside - 1)
        y = nside - 1 - (down & (nside - 1))
        up = (up - x) // nside
        down = down // nside
        face = 4 * (down - up - 1) + (((up + down) >> 1) & 3)
    return face * nside * nside + (_spread_bits(x) | (_spread_bits(y) << 1))


@njit(cache=True)
def _locate_point(lon, lat, nside, nest, index):
    """``(cells, weight, turn, ok)`` of a point: the places of its four pixels in a record;
    ``ok`` 0 for a position that is not finite and where the store lacks one of the four."""
    if not (math.isfinite(lon) and math.isfinite(lat)):
        return (0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0), 0
    ring, place, weight, turn = _ring_corners_point(lon, lat, nside)
    a, oka = _cell_point(ring[0], place[0], nside, nest, index)
    b, okb = _cell_point(ring[1], place[1], nside, nest, index)
    c, okc = _cell_point(ring[2], place[2], nside, nest, index)
    d, okd = _cell_point(ring[3], place[3], nside, nest, index)
    return (a, b, c, d), weight, turn, oka & okb & okc & okd


@njit(cache=True)
def _cell_point(ring, place, nside, nest, index):
    """``(cell, ok)``: where a record holds a pixel; ``(0, 0)`` where it does not."""
    if not nest:
        return _ring_start(ring, nside) + place, 1
    pixel = _ring_to_nest_point(ring, place, nside)
    if index.shape[0] == 0:
        return pixel, 1
    if pixel < index[0]:
        return 0, 0
    cell = _last_le(index, pixel)
    return (cell, 1) if index[cell] == pixel else (0, 0)


@njit(cache=True)
def _value_point(f, cell, w):
    """``(value, ok)`` of one record at a located point, ``(0.0, 0)`` where a pixel is not
    finite."""
    a, b, c, d = f[cell[0]], f[cell[1]], f[cell[2]], f[cell[3]]
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c) and math.isfinite(d)):
        return 0.0, 0
    return w[0] * a + w[1] * b + w[2] * c + w[3] * d, 1


@njit(cache=True)
def _vector_point(east, north, cell, w, turned, cos, sin):
    """``(u, v, ok)`` of one record at a located point; with ``turned`` the components of every
    pixel are turned to the meridian of the point first."""
    if not turned:
        u, ok_u = _value_point(east, cell, w)
        v, ok_v = _value_point(north, cell, w)
        return (u, v, 1) if ok_u and ok_v else (0.0, 0.0, 0)
    u = v = 0.0
    for i in range(4):
        e, n = east[cell[i]], north[cell[i]]
        u += w[i] * (cos[i] * e - sin[i] * n)
        v += w[i] * (sin[i] * e + cos[i] * n)
    return (u, v, 1) if math.isfinite(u) and math.isfinite(v) else (0.0, 0.0, 0)


@njit(parallel=True, cache=True)
def healpix_locate(lon, lat, nside, nest, index):
    """Locate points on a HEALPix grid.

    Parameters
    ----------
    lon, lat : np.ndarray
        ``(P,)`` float64 geographic coordinates in degrees.
    nside : int
        The resolution (a power of 2 with ``nest``).
    nest : bool
        The store is in NEST order; else RING.
    index : np.ndarray
        int64, the increasing NEST numbers of the pixels of a regional extract; empty
        when the store holds the whole sphere.

    Returns
    -------
    (cell, weight, ok)
        ``(P, 4)`` int64 places of the four pixels in a record, ``(P, 4)`` float64
        weights, and a uint8 flag: 0 (all 0) where the store lacks one of the four.
    """
    n = lon.shape[0]
    cell = np.zeros((n, 4), dtype=np.int64)
    weight = np.zeros((n, 4), dtype=np.float64)
    ok = np.zeros(n, dtype=np.uint8)
    for p in prange(n):
        c, w, _turn, found = _locate_point(lon[p], lat[p], nside, nest, index)
        if found:
            for i in range(4):
                cell[p, i] = c[i]
                weight[p, i] = w[i]
            ok[p] = 1
    return cell, weight, ok


@njit(parallel=True, cache=True)
def sample_healpix_stage(f_a, f_b, two, alpha, nside, nest, index, lon, lat, sel, R, rotated):
    """One HEALPix scalar field at the selected stage positions.

    The twin of :func:`kelp.numerics.stream_sampling.sample_latlon_stage`: ``f_a``,
    ``f_b`` are ``(ncells,)`` float64 records, ``nside``, ``nest``, ``index`` the grid (as
    :func:`healpix_locate`); every other argument and the result ``(value, ok)`` are the
    same.
    """
    n = lon.shape[0]
    value = np.zeros(n, dtype=np.float64)
    ok_out = np.zeros(n, dtype=np.float64)
    beta = 1.0 - alpha
    for p in prange(n):
        if not sel[p]:
            continue
        lo, la = lon[p], lat[p]
        if rotated:
            lo, la = _unrotate_point(lo, la, R)
        cell, w, _turn, ok = _locate_point(lo, la, nside, nest, index)
        if ok == 0:
            continue
        x, ok = _value_point(f_a, cell, w)
        if ok == 0:
            continue
        if two:
            xb, ok = _value_point(f_b, cell, w)
            if ok == 0:
                continue
            x = beta * x + alpha * xb
        value[p] = x
        ok_out[p] = 1.0
    return value, ok_out


@njit(parallel=True, cache=True)
def sample_healpix_vector_stage(east_a, north_a, east_b, north_b, two, alpha, nside, nest,
                                index, lon, lat, sel, R, rotated):
    """One HEALPix vector at the selected stage positions, in the tracking frame.

    The twin of :func:`kelp.numerics.stream_sampling.sample_latlon_vector_stage` with the
    grid of :func:`healpix_locate`; the result is ``(u, v, ok)``.
    """
    n = lon.shape[0]
    u_out = np.zeros(n, dtype=np.float64)
    v_out = np.zeros(n, dtype=np.float64)
    ok_out = np.zeros(n, dtype=np.float64)
    beta = 1.0 - alpha
    for p in prange(n):
        if not sel[p]:
            continue
        lo, la = lon[p], lat[p]
        if rotated:
            lo, la = _unrotate_point(lo, la, R)
        cell, w, turn, ok = _locate_point(lo, la, nside, nest, index)
        if ok == 0:
            continue
        turned = turn[0] != turn[1]          # in the caps
        cos = sin = turn
        if turned:
            cos = (math.cos(turn[0]), math.cos(turn[1]), math.cos(turn[2]), math.cos(turn[3]))
            sin = (math.sin(turn[0]), math.sin(turn[1]), math.sin(turn[2]), math.sin(turn[3]))
        u, v, ok = _vector_point(east_a, north_a, cell, w, turned, cos, sin)
        if ok == 0:
            continue
        if two:
            ub, vb, ok = _vector_point(east_b, north_b, cell, w, turned, cos, sin)
            if ok == 0:
                continue
            u = beta * u + alpha * ub
            v = beta * v + alpha * vb
        if rotated:
            u, v = _rotate_vector_point(u, v, lo, la, R)
        u_out[p] = u
        v_out[p] = v
        ok_out[p] = 1.0
    return u_out, v_out, ok_out
