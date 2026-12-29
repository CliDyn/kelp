"""Sampling of auxiliary-stream fields on a latitude-longitude grid.

The locator and the bilinear value of a rectilinear latitude-longitude grid
(CF conventions §4.1, §4.2, §5.1: 1-D coordinates, longitude in degrees east,
latitude in degrees north), both axes strictly increasing (a reader flips a
descending axis once).  Bilinear in degrees is the stencil of the CF/ESMF
regridding world ("bilinear" on a logically rectangular grid).

**The locator** (:func:`latlon_locate`), for a point ``(λ, φ)`` on a grid of
``nlon ≥ 2`` longitudes and ``nlat ≥ 2`` latitudes:

- ``λ' = λ`` when ``lon[0] ≤ λ < lon[0] + 360`` (its bits kept, so the
  closed east edge of a regional grid across 0 degrees stays exact), else
  ``λ' = lon[0] + mod(λ − lon[0], 360)``; ``i`` = the last index with
  ``lon[i] ≤ λ'`` (binary search: uneven spacing, e.g. Gaussian latitudes, is
  never assumed away).  The right column is ``i1 = i + 1`` at ``x1 = lon[i +
  1]`` when ``i < nlon − 1``; when ``i = nlon − 1``: on a periodic grid the
  wrap cell, ``i1 = 0`` at ``x1 = lon[0] + 360``; on a regional grid
  ``λ' = lon[nlon − 1]`` exactly (the closed upper end) takes the preceding
  cell (``i = nlon − 2``, ``wx = 1``) and ``λ' > lon[nlon − 1]`` has no value;
- ``φ < lat[0]`` or ``φ > lat[nlat − 1]`` has no value (a Gaussian grid
  leaves its polar caps without values); ``j`` = the last index with
  ``lat[j] ≤ φ``, ``φ = lat[nlat − 1]`` exactly takes the preceding cell
  (``j = nlat − 2``, ``wy = 1``); ``j1 = j + 1``;
- ``wx = (λ' − lon[i]) / (x1 − lon[i])``, ``wy = (φ − lat[j]) / (lat[j1] −
  lat[j])``.

No index past the last row or column is ever formed.

**The value** (:func:`latlon_value`), in this order of operations::

    (1 − wy)·((1 − wx)·f[j, i] + wx·f[j, i1]) + wy·((1 − wx)·f[j1, i] + wx·f[j1, i1])

computed only where the four corners of the located cell are finite; a
non-finite corner gives no value (``ok = 0``, value 0) whatever its weight, so
no ``0·NaN`` is formed and nothing is renormalised over the finite corners.

**In time** (:func:`sample_latlon`): each record is sampled in space first,
then ``(1 − α)·f_a + α·f_b`` per particle (``β = 1 − α``, two products, one
sum: the expression of ``core/io.py:_blend_kernel``); ``ok`` is the "and" of
both records.  One compiled function serves every caller, so two samples at
the same point and time are equal bit for bit.  ``fastmath`` is off.

**Vectors** (a role pair: geographic east and north components) reach every
module in the tracking frame.  Without ``mesh.rotation`` nothing is rotated.
With it:

- on a latitude-longitude grid, :func:`sample_latlon_vector` un-rotates the
  sample position (``core/rotation.py:unrotate_lonlat``), samples both
  components there and rotates the vector into the tracking frame at that
  geographic position (``rotate_vectors``);
- on the run's own mesh (``fesom2``, ``healpix`` streams: node fields),
  :func:`rotate_record_vectors` rotates each record once at load, node by
  node, with the factors the reader computed from the nodes' geographic
  coordinates (``mesh._vec_rot_factors["node"]``: ``u' = c·u − s·v``,
  ``v' = s·u + c·v``), bit for bit the reader's rotation of the run's own
  node velocities; the run's scalar sampler then samples the rotated
  components at the tracking-frame position.

**The run's own scalars** (:func:`sample_primary`): the once-per-step sample of
scalars of the run's own output (temperature, salinity, ...) at the step start,
on the records and the time weight of the step-start velocity.
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from numba import get_num_threads, njit, prange, types
from numba.extending import intrinsic, overload

from kelp.core.rotation import euler_matrix

__all__ = ["latlon_locate", "latlon_value", "sample_latlon", "sample_latlon_vector",
           "rotate_node_vectors", "rotate_record_vectors", "unrotate_points",
           "rotate_vectors_points", "sample_latlon_stage", "sample_latlon_vector_stage",
           "stage_inputs", "stage_guard", "sample_primary"]


# ---------------------------------------------------------------------------
# compiled rotation of points and vectors (the bits of core/rotation.py)
# ---------------------------------------------------------------------------
#
# ``unrotate_points`` and ``rotate_vectors_points`` repeat the NumPy
# expressions of ``core/rotation.py`` (``unrotate_lonlat``, ``rotate_vectors``)
# point by point in a parallel loop, so the stage samplers scale with the
# thread count.  Three details keep the bits:
#
# - ``sin`` and ``cos`` of one argument are two C library calls: ``cos`` reads
#   ``x + 0.0·sin(x)`` (``x`` itself for finite ``x``, ``cos`` being even), so
#   LLVM cannot merge them into one ``sincos(x)`` call, whose last bit differs
#   from ``sin`` / ``cos`` for a small share of arguments on glibc (NumPy's
#   float64 ``sin`` / ``cos`` are the C library's here);
# - the 3 x 3 products ``xyz @ R`` are the chain
#   ``fma(z, R2, fma(y, R1, fma(x, R0, +0.0)))``, the result of the BLAS
#   ``dgemm`` NumPy calls for two or more rows (an exact zero is +0.0); one
#   row goes through a non-fused product in NumPy, while the compiled form
#   is the same for every row count;
# - the sums over the three components run left to right, as ``sum(-1)``.


@njit(cache=True)
def _sin_cos(x):
    """``(sin(x), cos(x))`` as two separate C library calls (see the comment above)."""
    sx = math.sin(x)
    return sx, math.cos(x + 0.0 * sx)


def _fma(a, b, c):
    """``a·b + c`` with one rounding."""
    f = getattr(math, "fma", None)
    if f is not None:
        return f(a, b, c)
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        return a * b + c
    return float(Fraction(a) * Fraction(b) + Fraction(c))


@intrinsic
def _ir_fma(typingctx, a, b, c):
    if not all(isinstance(t, types.Float) for t in (a, b, c)):
        return None

    def codegen(context, builder, signature, args):
        return builder.fma(args[0], args[1], args[2])

    return types.float64(types.float64, types.float64, types.float64), codegen


@overload(_fma)
def _fma_compiled(a, b, c):
    return lambda a, b, c: _ir_fma(a, b, c)


_D2R = np.pi / 180.0      # np.deg2rad multiplies by this constant
_R2D = 180.0 / np.pi      # np.rad2deg likewise


@njit(cache=True)
def _to_lonlat_point(x, y, z):
    """``core/rotation.py:_to_lonlat`` of one point."""
    lon = math.atan2(y, x) * _R2D
    zc = z
    if zc < -1.0:
        zc = -1.0
    elif zc > 1.0:
        zc = 1.0
    lat = math.asin(zc) * _R2D
    lon = ((lon + 180.0) % 360.0) - 180.0
    return lon, lat


@njit(cache=True)
def _unrotate_point(lon, lat, R):
    """``core/rotation.py:unrotate_lonlat`` of one point (degrees in, degrees out)."""
    lo = lon * _D2R
    la = lat * _D2R
    slo, clo = _sin_cos(lo)
    sla, cl = _sin_cos(la)
    x = cl * clo
    y = cl * slo
    z = sla
    gx = _fma(z, R[2, 0], _fma(y, R[1, 0], _fma(x, R[0, 0], 0.0)))
    gy = _fma(z, R[2, 1], _fma(y, R[1, 1], _fma(x, R[0, 1], 0.0)))
    gz = _fma(z, R[2, 2], _fma(y, R[1, 2], _fma(x, R[0, 2], 0.0)))
    return _to_lonlat_point(gx, gy, gz)


@njit(cache=True)
def _rotate_vector_point(uu, vv, lon_g, lat_g, R):
    """``core/rotation.py:rotate_vectors`` of one vector ``(uu, vv)`` at the
    geographic position ``(lon_g, lat_g)`` (degrees)."""
    lo = lon_g * _D2R
    la = lat_g * _D2R
    slo, clo = _sin_cos(lo)
    sla, cla = _sin_cos(la)
    # the geographic basis (_east_north) and the 3-D vector
    w0 = uu * (-slo) + vv * (-sla * clo)
    w1 = uu * clo + vv * (-sla * slo)
    w2 = uu * 0.0 + vv * cla
    # vec3 @ R.T
    r0 = _fma(w2, R[0, 2], _fma(w1, R[0, 1], _fma(w0, R[0, 0], 0.0)))
    r1 = _fma(w2, R[1, 2], _fma(w1, R[1, 1], _fma(w0, R[1, 0], 0.0)))
    r2 = _fma(w2, R[2, 2], _fma(w1, R[2, 1], _fma(w0, R[2, 0], 0.0)))
    # the rotated image of the position (rotate_lonlat: _to_xyz @ R.T)
    x = cla * clo
    y = cla * slo
    z = sla
    gx = _fma(z, R[0, 2], _fma(y, R[0, 1], _fma(x, R[0, 0], 0.0)))
    gy = _fma(z, R[1, 2], _fma(y, R[1, 1], _fma(x, R[1, 0], 0.0)))
    gz = _fma(z, R[2, 2], _fma(y, R[2, 1], _fma(x, R[2, 0], 0.0)))
    lon_r, lat_r = _to_lonlat_point(gx, gy, gz)
    # the rotated basis there and the components
    lo_r = lon_r * _D2R
    la_r = lat_r * _D2R
    s_lo, c_lo = _sin_cos(lo_r)
    s_la, c_la = _sin_cos(la_r)
    return ((r0 * (-s_lo) + r1 * c_lo) + r2 * 0.0,
            (r0 * (-s_la * c_lo) + r1 * (-s_la * s_lo)) + r2 * c_la)


@njit(parallel=True, cache=True)
def unrotate_points(lon, lat, R):
    """Rotated-frame positions to geographic ones, in a parallel loop.

    Parameters
    ----------
    lon, lat : np.ndarray
        ``(P,)`` float64 rotated-frame longitude and latitude in degrees.
    R : np.ndarray
        ``(3, 3)`` float64 Euler matrix (``core/rotation.py:euler_matrix``).

    Returns
    -------
    (lon_geo, lat_geo)
        ``(P,)`` float64: ``core/rotation.py:unrotate_lonlat`` bit for bit
        (for one point, the fused product of the module comment).
    """
    n = lon.shape[0]
    lon_g = np.empty(n, dtype=np.float64)
    lat_g = np.empty(n, dtype=np.float64)
    for p in prange(n):
        lon_g[p], lat_g[p] = _unrotate_point(lon[p], lat[p], R)
    return lon_g, lat_g


@njit(parallel=True, cache=True)
def rotate_vectors_points(u, v, lon_g, lat_g, R, ok):
    """Geographic vectors into the rotated frame, in a parallel loop.

    Parameters
    ----------
    u, v : np.ndarray
        ``(P,)`` float64 east and north components at the geographic
        positions ``lon_g``, ``lat_g`` (degrees).
    R : np.ndarray
        ``(3, 3)`` float64 Euler matrix.
    ok : np.ndarray
        ``(P,)`` uint8; where 0 both results are +0.0.

    Returns
    -------
    (u_rot, v_rot)
        ``(P,)`` float64: ``core/rotation.py:rotate_vectors`` bit for bit
        where ``ok`` is 1 (for one point, the fused product of the module
        comment).
    """
    n = u.shape[0]
    u_out = np.zeros(n, dtype=np.float64)
    v_out = np.zeros(n, dtype=np.float64)
    for p in prange(n):
        if ok[p] == 0:
            continue
        u_out[p], v_out[p] = _rotate_vector_point(u[p], v[p], lon_g[p], lat_g[p], R)
    return u_out, v_out


@njit(cache=True)
def _last_le(a, x):
    """The last index ``k`` with ``a[k] <= x`` (``a`` increasing, ``a[0] <= x``)."""
    lo = 0
    hi = a.shape[0] - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if a[mid] <= x:
            lo = mid
        else:
            hi = mid - 1
    return lo


@njit(cache=True)
def _locate_point(lam_in, phi, grid_lon, grid_lat, periodic):
    """:func:`latlon_locate` of one point: ``(i, i1, j, j1, wx, wy, ok)``, all 0
    where ``ok`` is 0."""
    nlon = grid_lon.shape[0]
    nlat = grid_lat.shape[0]
    lon0 = grid_lon[0]
    if not (np.isfinite(lam_in) and np.isfinite(phi)):
        return 0, 0, 0, 0, 0.0, 0.0, 0
    if phi < grid_lat[0] or phi > grid_lat[nlat - 1]:
        return 0, 0, 0, 0, 0.0, 0.0, 0
    # a point already in [lon0, lon0 + 360) keeps its bits (the closed
    # east edge of a regional grid stays exact); others are wrapped
    if lon0 <= lam_in and lam_in < lon0 + 360.0:
        lam = lam_in
    else:
        lam = lon0 + ((lam_in - lon0) % 360.0)
    i = _last_le(grid_lon, lam)
    if i < nlon - 1:
        i1 = i + 1
        x1 = grid_lon[i + 1]
    elif periodic:
        i1 = 0
        x1 = lon0 + 360.0
    elif lam == grid_lon[nlon - 1]:
        i = nlon - 2
        i1 = nlon - 1
        x1 = grid_lon[nlon - 1]
    else:
        return 0, 0, 0, 0, 0.0, 0.0, 0
    j = _last_le(grid_lat, phi)
    if j == nlat - 1:
        j = nlat - 2
    j1 = j + 1
    wx = (lam - grid_lon[i]) / (x1 - grid_lon[i])
    wy = (phi - grid_lat[j]) / (grid_lat[j1] - grid_lat[j])
    return i, i1, j, j1, wx, wy, 1


@njit(cache=True)
def _value_point(f, i, i1, j, j1, wx, wy):
    """:func:`latlon_value` of one located point: ``(value, ok)``, ``(0.0, 0)``
    where a corner is not finite."""
    c00 = f[j, i]
    c01 = f[j, i1]
    c10 = f[j1, i]
    c11 = f[j1, i1]
    if not (np.isfinite(c00) and np.isfinite(c01) and np.isfinite(c10)
            and np.isfinite(c11)):
        return 0.0, 0
    x = wx
    y = wy
    return ((1.0 - y) * ((1.0 - x) * c00 + x * c01)
            + y * ((1.0 - x) * c10 + x * c11)), 1


@njit(parallel=True, cache=True)
def latlon_locate(lon, lat, grid_lon, grid_lat, periodic):
    """Locate points in a latitude-longitude grid.

    Parameters
    ----------
    lon, lat : np.ndarray
        ``(P,)`` float64 point coordinates in degrees.
    grid_lon, grid_lat : np.ndarray
        ``(nlon,)``, ``(nlat,)`` float64, strictly increasing, both ``>= 2``.
    periodic : bool
        True when the grid wraps in longitude.

    Returns
    -------
    (i, i1, j, j1, wx, wy, ok)
        int64 column and row indices of the cell's corners, float64 weights
        in ``[0, 1]`` and a uint8 flag (1 where the point has a cell); where
        ``ok`` is 0 the indices and weights are 0.
    """
    n = lon.shape[0]
    i_out = np.zeros(n, dtype=np.int64)
    i1_out = np.zeros(n, dtype=np.int64)
    j_out = np.zeros(n, dtype=np.int64)
    j1_out = np.zeros(n, dtype=np.int64)
    wx_out = np.zeros(n, dtype=np.float64)
    wy_out = np.zeros(n, dtype=np.float64)
    ok_out = np.zeros(n, dtype=np.uint8)
    for p in prange(n):
        i, i1, j, j1, wx, wy, ok = _locate_point(lon[p], lat[p], grid_lon, grid_lat, periodic)
        if ok == 0:
            continue
        i_out[p] = i
        i1_out[p] = i1
        j_out[p] = j
        j1_out[p] = j1
        wx_out[p] = wx
        wy_out[p] = wy
        ok_out[p] = 1
    return i_out, i1_out, j_out, j1_out, wx_out, wy_out, ok_out


@njit(parallel=True, cache=True)
def latlon_value(f, i, i1, j, j1, wx, wy, ok):
    """The bilinear value of ``f`` at located points.

    Parameters
    ----------
    f : np.ndarray
        ``(nlat, nlon)`` float64 field on the grid.
    i, i1, j, j1, wx, wy, ok
        The output of :func:`latlon_locate`.

    Returns
    -------
    (value, ok)
        float64 ``(P,)`` values and uint8 ``(P,)`` flags: 0 (value 0) where
        the point has no cell or a corner of its cell is not finite.
    """
    n = i.shape[0]
    value = np.zeros(n, dtype=np.float64)
    ok_out = np.zeros(n, dtype=np.uint8)
    for p in prange(n):
        if ok[p] == 0:
            continue
        value[p], ok_out[p] = _value_point(f, i[p], i1[p], j[p], j1[p], wx[p], wy[p])
    return value, ok_out


@njit(parallel=True, cache=True)
def _blend(va, vb, alpha):
    """``(1 − alpha)·va + alpha·vb`` per element (``core/io.py:_blend_kernel``)."""
    n = va.shape[0]
    out = np.empty(n, dtype=np.float64)
    beta = 1.0 - alpha
    for p in prange(n):
        out[p] = beta * va[p] + alpha * vb[p]
    return out


# ---------------------------------------------------------------------------
# the stage passes of the velocity terms (one launch per field and stage)
# ---------------------------------------------------------------------------
#
# A velocity term samples its stream fields at every integrator stage, in the
# fused twins once per block of slots.  The passes below do a whole field of
# one stage in one parallel loop, on the stage arrays themselves (every slot,
# the unselected ones 0): the un-rotation, the locator, the bilinear values of
# one or two records, the time blend and the rotation of a vector are the
# per-point helpers of the functions above, so the values are those of
# ``sample_latlon`` / ``sample_latlon_vector`` gathered at the selected slots
# and scattered back, bit for bit.  ``stage_inputs`` and ``stage_guard`` are the
# NumPy element-wise expressions of ``engine/velocity_terms.py:stage_terms``
# (the selection, the stage age, the physical ocean velocity; the guard).


@njit(parallel=True, cache=True)
def sample_latlon_stage(f_a, f_b, two, alpha, grid_lon, grid_lat, periodic, lon, lat, sel,
                        R, rotated):
    """One latitude-longitude scalar field at the selected stage positions.

    Parameters
    ----------
    f_a, f_b : np.ndarray
        ``(nlat, nlon)`` float64 field of the first and the second record
        (``f_b`` is not read when ``two`` is False).
    two : bool
        Two records (blended with ``alpha``) or one.
    alpha : float
        The time weight of the second record.
    grid_lon, grid_lat, periodic
        The grid (as :func:`latlon_locate`).
    lon, lat : np.ndarray
        ``(n,)`` float64 stage positions in degrees, in the tracking frame.
    sel : np.ndarray
        ``(n,)`` bool: the slots sampled.
    R : np.ndarray
        ``(3, 3)`` float64 Euler matrix (read when ``rotated``).
    rotated : bool
        The positions are un-rotated first (:func:`unrotate_points`).

    Returns
    -------
    (value, ok)
        ``(n,)`` float64 each: :func:`sample_latlon` of the field at the
        geographic positions of the selected slots, ``ok`` 1.0 or 0.0; every
        other slot, and a slot without a value, 0.0 and 0.0.
    """
    n = lon.shape[0]
    value = np.empty(n, dtype=np.float64)
    ok_out = np.empty(n, dtype=np.float64)
    beta = 1.0 - alpha
    for p in prange(n):
        value[p] = 0.0
        ok_out[p] = 0.0
        if not sel[p]:
            continue
        lo = lon[p]
        la = lat[p]
        if rotated:
            lo, la = _unrotate_point(lo, la, R)
        i, i1, j, j1, wx, wy, okl = _locate_point(lo, la, grid_lon, grid_lat, periodic)
        if okl == 0:
            continue
        va, oka = _value_point(f_a, i, i1, j, j1, wx, wy)
        if oka == 0:
            continue
        if two:
            vb, okb = _value_point(f_b, i, i1, j, j1, wx, wy)
            if okb == 0:
                continue
            va = beta * va + alpha * vb
        value[p] = va
        ok_out[p] = 1.0
    return value, ok_out


@njit(parallel=True, cache=True)
def sample_latlon_vector_stage(east_a, north_a, east_b, north_b, two, alpha, grid_lon,
                               grid_lat, periodic, lon, lat, sel, R, rotated):
    """One latitude-longitude vector at the selected stage positions, in the
    tracking frame.

    Parameters as :func:`sample_latlon_stage`, with the east and north
    components of each record (``east_b``, ``north_b`` not read when ``two`` is
    False).

    Returns
    -------
    (u, v, ok)
        ``(n,)`` float64 each: :func:`sample_latlon_vector` at the selected
        slots (``rotated``: with the Euler matrix ``R``; else not rotated),
        ``ok`` 1.0 where both components have a value in every record read;
        every other slot 0.0, 0.0 and 0.0.
    """
    n = lon.shape[0]
    u_out = np.empty(n, dtype=np.float64)
    v_out = np.empty(n, dtype=np.float64)
    ok_out = np.empty(n, dtype=np.float64)
    beta = 1.0 - alpha
    for p in prange(n):
        u_out[p] = 0.0
        v_out[p] = 0.0
        ok_out[p] = 0.0
        if not sel[p]:
            continue
        lo = lon[p]
        la = lat[p]
        if rotated:
            lo, la = _unrotate_point(lo, la, R)
        i, i1, j, j1, wx, wy, okl = _locate_point(lo, la, grid_lon, grid_lat, periodic)
        if okl == 0:
            continue
        ue, ok_e = _value_point(east_a, i, i1, j, j1, wx, wy)
        vn, ok_n = _value_point(north_a, i, i1, j, j1, wx, wy)
        if ok_e == 0 or ok_n == 0:
            continue
        if two:
            ueb, ok_eb = _value_point(east_b, i, i1, j, j1, wx, wy)
            vnb, ok_nb = _value_point(north_b, i, i1, j, j1, wx, wy)
            if ok_eb == 0 or ok_nb == 0:
                continue
            ue = beta * ue + alpha * ueb
            vn = beta * vn + alpha * vnb
        if rotated:
            ue, vn = _rotate_vector_point(ue, vn, lo, la, R)
        u_out[p] = ue
        v_out[p] = vn
        ok_out[p] = 1.0
    return u_out, v_out, ok_out


@njit(parallel=True, cache=True)
def stage_inputs(mask, ok, age0, has_age0, age_add, U, V, time_dir):
    """The per-slot inputs of a stage's terms, in one parallel pass.

    Parameters
    ----------
    mask, ok : np.ndarray
        ``(n,)`` bool or integer: the stage's mask and the ocean's verdict.
    age0 : np.ndarray
        ``(n,)`` float64 step-start ages (read when ``has_age0``).
    has_age0 : bool
    age_add : float
        ``c_k · step_len``.
    U, V : np.ndarray
        ``(n,)`` float64 ocean velocity as the interpolation returns it.
    time_dir : float

    Returns
    -------
    (sel, age, u_base, v_base)
        New arrays: ``sel = mask & ok`` (bool, each read as ``!= 0``),
        ``age = age0 + age_add`` (``age_add`` everywhere without ``age0``),
        ``u_base = time_dir·U``, ``v_base = time_dir·V``: the NumPy
        expressions of ``stage_terms`` element by element.
    """
    n = U.shape[0]
    sel = np.empty(n, dtype=np.bool_)
    age = np.empty(n, dtype=np.float64)
    u_base = np.empty(n, dtype=np.float64)
    v_base = np.empty(n, dtype=np.float64)
    for p in prange(n):
        sel[p] = (mask[p] != 0) and (ok[p] != 0)
        if has_age0:
            age[p] = age0[p] + age_add
        else:
            age[p] = age_add
        u_base[p] = time_dir * U[p]
        v_base[p] = time_dir * V[p]
    return sel, age, u_base, v_base


@njit(parallel=True, cache=True)
def stage_guard(U, V, ok, S_u, S_v, fail, ok_zero):
    """The guard of a stage in one parallel pass: ``select(S == 0, U, U + S)``
    for both components (``np.where(S_u == 0, U, U + S_u)``) and ``ok`` set to
    ``ok_zero`` (0 of ``ok``'s dtype) where ``fail != 0``.

    Parameters
    ----------
    U, V, S_u, S_v : np.ndarray
        ``(n,)`` float64.
    ok : np.ndarray
        ``(n,)`` bool or integer.
    fail : np.ndarray
        ``(n,)`` integer.
    ok_zero
        0 as a scalar of ``ok``'s dtype.

    Returns
    -------
    (U_eff, V_eff, ok_eff)
        New arrays: float64, float64 and ``ok``'s dtype.
    """
    n = U.shape[0]
    U_eff = np.empty(n, dtype=np.float64)
    V_eff = np.empty(n, dtype=np.float64)
    ok_eff = np.empty_like(ok)
    for p in prange(n):
        su = S_u[p]
        sv = S_v[p]
        U_eff[p] = U[p] if su == 0 else U[p] + su
        V_eff[p] = V[p] if sv == 0 else V[p] + sv
        ok_eff[p] = ok_zero if fail[p] != 0 else ok[p]
    return U_eff, V_eff, ok_eff


def sample_latlon(fields_a: Sequence[np.ndarray], fields_b: Optional[Sequence[np.ndarray]],
                  alpha: float, grid, lon: np.ndarray, lat: np.ndarray
                  ) -> Tuple[List[np.ndarray], np.ndarray]:
    """Sample fields of one or two records at points.

    Parameters
    ----------
    fields_a : sequence of np.ndarray
        ``(nlat, nlon)`` float64 fields of the first record (on ``grid``).
    fields_b : sequence of np.ndarray or None
        The same fields of the second record, or None for a sample time on a
        record (``fields_a`` alone, no weight formed).
    alpha : float
        The time weight of the second record, strictly inside ``(0, 1)``
        between records (ignored with ``fields_b`` None).
    grid : LatLonGrid
        The grid (``lon``, ``lat``, ``periodic``).
    lon, lat : np.ndarray
        ``(P,)`` geographic point coordinates in degrees.

    Returns
    -------
    (values, ok)
        One float64 ``(P,)`` array per field and one uint8 ``(P,)`` flag:
        1 where every field has a value in every record read; where it is 0
        every value is 0.
    """
    lon = np.ascontiguousarray(lon, dtype=np.float64)
    lat = np.ascontiguousarray(lat, dtype=np.float64)
    i, i1, j, j1, wx, wy, ok = latlon_locate(
        lon, lat, np.ascontiguousarray(grid.lon, dtype=np.float64),
        np.ascontiguousarray(grid.lat, dtype=np.float64), bool(grid.periodic))
    ok_all = ok.copy()
    values = []
    for k, fa in enumerate(fields_a):
        va, oka = latlon_value(np.ascontiguousarray(fa, dtype=np.float64),
                               i, i1, j, j1, wx, wy, ok)
        ok_all &= oka
        if fields_b is None:
            values.append(va)
            continue
        vb, okb = latlon_value(np.ascontiguousarray(fields_b[k], dtype=np.float64),
                               i, i1, j, j1, wx, wy, ok)
        ok_all &= okb
        values.append(_blend(va, vb, float(alpha)))
    bad = ok_all == 0
    if bad.any():
        for v in values:
            v[bad] = 0.0
    return values, ok_all


def sample_latlon_vector(east_a: np.ndarray, north_a: np.ndarray,
                         east_b: Optional[np.ndarray], north_b: Optional[np.ndarray],
                         alpha: float, grid, lon: np.ndarray, lat: np.ndarray,
                         angles: Optional[Tuple[float, float, float]]
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample a geographic vector on a latitude-longitude grid in the
    tracking frame.

    Parameters
    ----------
    east_a, north_a : np.ndarray
        ``(nlat, nlon)`` float64 geographic east and north components of the
        first record.
    east_b, north_b : np.ndarray or None
        The second record, or both None for a sample time on a record.
    alpha : float
        The time weight of the second record (see :func:`sample_latlon`).
    grid : LatLonGrid
        The grid.
    lon, lat : np.ndarray
        ``(P,)`` sample positions in degrees, in the tracking frame (the
        rotated frame of the mesh when ``angles`` is set, else geographic).
    angles : tuple of three floats or None
        The mesh's Euler angles (``mesh.rotation_angles``), or None.

    Returns
    -------
    (u, v, ok)
        float64 ``(P,)`` east and north components in the tracking frame and
        a uint8 ``(P,)`` flag, 1 only where both components have a value in
        every record read; where it is 0, ``u = v = 0``.

    Notes
    -----
    With ``angles`` None this is :func:`sample_latlon` of the two components,
    bit for bit.  Otherwise the positions are un-rotated
    (:func:`unrotate_points`, ``unrotate_lonlat`` bit for bit), both
    components sampled there, and the vector rotated into the tracking
    frame at that geographic position (:func:`rotate_vectors_points`,
    ``rotate_vectors`` bit for bit), in parallel loops.
    """
    if (east_b is None) != (north_b is None):
        raise ValueError("east_b and north_b must both be given or both be None")
    fields_b = None if east_b is None else [east_b, north_b]
    if angles is None:
        (u, v), ok = sample_latlon([east_a, north_a], fields_b, alpha, grid, lon, lat)
        return u, v, ok
    R = np.ascontiguousarray(euler_matrix(*(float(a) for a in angles)), dtype=np.float64)
    lon_g, lat_g = unrotate_points(np.ascontiguousarray(lon, dtype=np.float64),
                                   np.ascontiguousarray(lat, dtype=np.float64), R)
    (ue, vn), ok = sample_latlon([east_a, north_a], fields_b, alpha, grid, lon_g, lat_g)
    u, v = rotate_vectors_points(ue, vn, lon_g, lat_g, R, ok)
    return u, v, ok


def rotate_node_vectors(east: np.ndarray, north: np.ndarray, mesh
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate geographic node vectors into the frame of ``mesh``.

    Parameters
    ----------
    east, north : np.ndarray
        ``(N,)`` or ``(L, N)`` float64 geographic components at the mesh
        nodes (the last axis is the node axis).
    mesh : Mesh
        The run's mesh; with ``mesh.rotation_angles`` None the inputs are
        returned as they are (the same objects).

    Returns
    -------
    (east, north)
        ``c·u − s·v`` and ``s·u + c·v`` with ``(c, s) =
        mesh._vec_rot_factors["node"]`` (the tangent-plane rotation of each
        node, computed by the reader from the nodes' geographic
        coordinates), new float64 arrays; a 2-D record is rotated row by row
        with the same per-element operations (no whole-field temporaries).
    """
    if getattr(mesh, "rotation_angles", None) is None:
        return east, north
    c, s = mesh._vec_rot_factors["node"]
    east = np.asarray(east, dtype=np.float64)
    north = np.asarray(north, dtype=np.float64)
    if east.shape != north.shape or east.shape[-1] != c.shape[0]:
        raise ValueError(
            f"vector components of shapes {east.shape} and {north.shape} on a mesh "
            f"of {c.shape[0]} nodes")
    if east.ndim == 1:
        return c * east - s * north, s * east + c * north
    out_e = np.empty(east.shape, dtype=np.float64)
    out_n = np.empty(east.shape, dtype=np.float64)
    for k in range(east.shape[0]):
        out_e[k] = c * east[k] - s * north[k]
        out_n[k] = s * east[k] + c * north[k]
    return out_e, out_n


def rotate_record_vectors(record: Mapping[str, np.ndarray], grid,
                          pairs: Sequence[Tuple[str, str]]) -> Dict[str, np.ndarray]:
    """Rotate the vectors of one stream record into the tracking frame, once,
    at load.

    Parameters
    ----------
    record : mapping
        ``{key: array}`` as a stream reader's ``read_stream_record`` returns
        it (keys: role names).
    grid
        The stream's grid.  A mesh grid (``grid.mesh``: the run's mesh) on a
        rotated mesh rotates the pairs node by node
        (:func:`rotate_node_vectors`); a latitude-longitude or HEALPix grid (no
        ``mesh``) keeps geographic components, which are rotated at the sample
        position (:func:`sample_latlon_vector`,
        :func:`kelp.numerics.healpix_sampling.sample_healpix_vector_stage`); a speed
        through a cell side (``mesh.sides``) is the same in every frame.
    pairs : sequence of (east key, north key)
        The vector roles of the stream (``StreamField.role``,
        ``StreamField.north``).  A pair listed twice is rotated once; a key
        in two different pairs is refused (resolution never builds one).

    Returns
    -------
    dict
        The record with the pairs' arrays replaced by their rotated
        components; every other key, and the whole record without a
        rotation, holds the same arrays as ``record``.
    """
    unique = list(dict.fromkeys((str(e), str(n)) for e, n in pairs))
    seen: Dict[str, Tuple[str, str]] = {}
    for e, n in unique:
        for key in (e, n):
            if seen.setdefault(key, (e, n)) != (e, n):
                a, b = seen[key]
                raise ValueError(
                    f"stream role {key!r} belongs to the vectors ({a}, {b}) and ({e}, {n}); "
                    "a component belongs to one vector")
    out = dict(record)
    mesh = getattr(grid, "mesh", None)
    if (mesh is None or getattr(mesh, "rotation_angles", None) is None
            or getattr(mesh, "sides", None) is not None):
        return out
    for e, n in unique:
        out[e], out[n] = rotate_node_vectors(record[e], record[n], mesh)
    return out


# ---------------------------------------------------------------------------
# scalars of the run's own output, once per step
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _live_rows(status, live, nearest, n_chunks):
    """The slots whose status ``s`` has ``live[s]`` in ascending order (int64), and how
    many of them have no anchor (``nearest < 0``): a count per chunk, then the fill."""
    n = status.shape[0]
    size = (n + n_chunks - 1) // n_chunks
    start = np.zeros(n_chunks + 1, dtype=np.int64)
    bare = np.zeros(n_chunks, dtype=np.int64)
    for c in prange(n_chunks):
        k = 0
        m = 0
        for p in range(c * size, min(n, (c + 1) * size)):
            if live[status[p]]:
                k += 1
                if nearest[p] < 0:
                    m += 1
        start[c + 1] = k
        bare[c] = m
    for c in range(n_chunks):
        start[c + 1] += start[c]
    rows = np.empty(start[n_chunks], dtype=np.int64)
    for c in prange(n_chunks):
        k = start[c]
        for p in range(c * size, min(n, (c + 1) * size)):
            if live[status[p]]:
                rows[k] = p
                k += 1
    return rows, bare.sum()


@njit(parallel=True, cache=True)
def _to_slots(values, rows, n):
    """``(field, ok)`` of length ``n`` from the samples of ``rows``: the value and 1
    where it is finite, 0 and 0 elsewhere."""
    field = np.zeros(n, dtype=np.float64)
    ok = np.zeros(n, dtype=np.float64)
    for j in prange(rows.shape[0]):
        v = values[j]
        if np.isfinite(v):
            field[rows[j]] = v
            ok[rows[j]] = 1.0
    return field, ok


#: a depth (m) at which a column holds the value of its lowest layer
_BELOW_EVERY_BED = 1.0e5


def sample_primary(fields, payload, mesh, state, *, sample_interp: str, Dmin: float,
                   three_d: bool, depths: Optional[Mapping[str, np.ndarray]] = None
                   ) -> Dict[Tuple[str, int, str], Tuple[np.ndarray, np.ndarray]]:
    """The once-per-step samples of scalars of the run's own output, at the step start.

    **In time** a sample takes the records and the weight of the step-start
    velocity, from ``payload`` itself: between two records (a
    :class:`~kelp.core.io.LazyLerpField`) its two snapshots at its ``alpha``,
    each sampled in space first, then ``(1 − α)·x_a + α·x_b``; on a record, and
    in discrete mode, the one snapshot it is.  On a sigma mesh each snapshot's
    column takes that snapshot's own surface elevation.

    **Near the bed** of a z-level mesh the value of a node's last wet layer
    holds below the mid-depth of that layer; what the store holds below the bed
    never enters (``hold_bed``, :func:`kelp.numerics.sampling._bed_columns`).
    A missing value in a wet layer stays missing.

    **With velocities on the cell sides** (``mesh.sides``) a sample is the value
    in the containing cell, linear in depth between the centres of its layers, with
    ``sample_interp`` ``"nearest"`` that of the layer
    (:func:`kelp.numerics.side_velocity.sample_side_cells`, one containment
    search for all variables and both snapshots); the lowest wet layer holds at
    and below the cell's floor, and a dry cell gives no value.  Where the layers move, the
    place among them is that of the depth at the instant (the ``stretch`` of ``payload``), one
    for both snapshots.

    **In space** elsewhere the run's scalar sampler
    (:func:`kelp.numerics.sampling.sample_scalars_bracketed_compact`, one call
    for all distinct variables) at the positions of ``state``, for the
    statuses with a live position (``ALIVE``, ``SURFACED``, ``SETTLED``,
    ``BEACHED``).  The anchor is ``state.nearest_node``; a particle that has
    none yet (−1: the first step of a call, the step a particle is released
    at — the integrator fills it later in the step) gets the nearest node of
    its position in a local copy.  ``state`` is not changed.

    On a sigma mesh a ``SETTLED`` particle (not a berg aground) is read in the lowest layer of each record: the bed it
    rests on lies at another depth below the surface in each of them.

    Parameters
    ----------
    fields : sequence of kelp.engine.registry.PrimaryField
        The ``module_id``, ``role`` and ``source_var`` of each are read.
    payload : VelocityField or LazyLerpField
        The step-start velocity, with every ``source_var`` in its ``scalars``.
    mesh : Mesh
    state : ParticleState
        The step-start state.
    sample_interp : str
        ``numerics.sample_interp``.
    Dmin : float
        ``numerics.Dmin``.
    three_d : bool
        A 3-D run: fields with a vertical dimension are read at ``state.z``.
    depths : mapping, optional
        ``{property: depth of every particle, m}`` for the fields whose ``depth_from`` names
        a property: they are read there in place of ``state.z``.

    Returns
    -------
    dict
        ``("primary", module_id, role) -> (field, ok)`` (float64 arrays of
        length ``P``; field 0 where ``ok`` is 0).  Fields of one variable
        at one depth share their arrays.

    Raises
    ------
    ValueError
        The payload does not hold a variable (a caller of the tracking loop
        that left it out of ``sample_vars``).
    """
    from kelp.core.io import LazyLerpField
    from kelp.core.mesh import find_nearest_nodes
    from kelp.core.particles import ParticleStatus as S, StatusReason
    from kelp.numerics.sampling import sample_scalars_bracketed_compact
    from kelp.numerics.side_velocity import sample_side_cells

    if depths is not None:
        # one call per depth: the particle's own, then every property that gives one
        by_depth: Dict[Optional[str], list] = {}
        for f in fields:
            by_depth.setdefault(f.depth_from, []).append(f)
        out: Dict[Tuple[str, int, str], Tuple[np.ndarray, np.ndarray]] = {}
        for name, group in by_depth.items():
            at = state if name is None else state.replace(
                z=np.ascontiguousarray(depths[name], dtype=np.float64))
            out.update(sample_primary(group, payload, mesh, at, sample_interp=sample_interp,
                                      Dmin=Dmin, three_d=three_d))
        return out
    names = list(dict.fromkeys(f.source_var for f in fields))
    if not names:
        return {}
    if isinstance(payload, LazyLerpField):
        snap_a, snap_b, alpha = payload.vel_a, payload.vel_b, float(payload.alpha)
    else:
        snap_a, snap_b, alpha = payload, None, 0.0

    def scalars(snap):
        held = snap.scalars or {}
        for name in names:
            if name not in held:
                raise ValueError(f"the step's fields hold no scalar {name!r}, which a module reads "
                                 "once per step; valid: sample_vars with every name of "
                                 "ResolvedModules.primary_scalars")
        return [held[name] for name in names]

    n = int(state.n_particles)
    nearest = np.ascontiguousarray(state.nearest_node)
    live = np.zeros(int(max(S)) + 1, dtype=np.bool_)
    live[[int(S.ALIVE), int(S.SURFACED), int(S.SETTLED), int(S.BEACHED)]] = True
    rows, bare = _live_rows(np.ascontiguousarray(state.status), live, nearest,
                            max(1, int(get_num_threads())))
    if bare:
        miss = rows[nearest[rows] < 0]
        nearest = nearest.copy()
        nearest[miss] = find_nearest_nodes(mesh, state.lon[miss], state.lat[miss])
    if mesh.sides is not None:
        both = scalars(snap_a) + ([] if snap_b is None else scalars(snap_b))
        values = sample_side_cells(both, mesh, state.lon[rows], state.lat[rows],
                                   state.z[rows] if three_d else None, nearest=nearest[rows],
                                   hold_bed=True, stretch=getattr(payload, "stretch", None),
                                   method=sample_interp)
        if snap_b is not None:
            k = len(names)
            values = [(1.0 - alpha) * xa + alpha * xb for xa, xb in zip(values[:k], values[k:])]
    else:
        z = state.z if three_d else None
        at_rest = np.asarray(state.status) == int(S.SETTLED)
        if state.failure_reason is not None:        # a berg aground floats: its depths are its own
            at_rest &= np.asarray(state.failure_reason) != int(StatusReason.GROUNDED)
        if three_d and mesh.vertical_coord == "sigma" and at_rest.any():
            # the bed of either record: its depth below the surface of that record is not state.z
            z = np.where(at_rest, _BELOW_EVERY_BED, z)
        values = sample_scalars_bracketed_compact(
            scalars(snap_a), None if snap_b is None else scalars(snap_b), alpha, mesh, state.lon,
            state.lat, rows, z, nearest=nearest, eta_a=snap_a.eta,
            eta_b=None if snap_b is None else snap_b.eta, method=sample_interp, Dmin=float(Dmin),
            alpha_snap=0.0, hold_bed=True)
    got = {name: _to_slots(v, rows, n) for name, v in zip(names, values)}
    return {("primary", int(f.module_id), f.role): got[f.source_var] for f in fields}
