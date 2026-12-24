"""Bilinear value of a longitude-latitude field at positions.

The values stand at cell centres of a rectilinear grid.  A value is NaN outside the hull of
the centres, next to a cell without a value and at a non-finite position; on a grid of 360
degrees the last column and the first are neighbours.  Used by the static fields of the in-run
statistics (``statistics/fields.py``) and by the maps of the user (``numerics/map_sampling.py``).
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import numpy as np

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

__all__ = ["bilinear"]


@njit(cache=True)
def _last_le(a: np.ndarray, x: float) -> int:
    """Index of the last element of the ascending ``a`` that is ``<= x``
    (``-1`` when none is): ``searchsorted(a, x, "right") - 1``."""
    lo = 0
    hi = a.shape[0]
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= x:
            lo = mid + 1
        else:
            hi = mid
    return lo - 1


@njit(cache=True)
def _bilinear_cell(lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool, x: float,
                   y: float) -> Tuple[bool, int, int, int, float, float]:
    """The corners and weights of one position: ``(ok, j, i, i1, tx, ty)``.

    ``ok`` is false at a non-finite position, outside the hull of the centres
    and past the last column of a regional grid (the value is then NaN).
    """
    if not (math.isfinite(x) and math.isfinite(y)):
        return False, 0, 0, 0, 0.0, 0.0
    nlon = lon_c.shape[0]
    nlat = lat_c.shape[0]
    c0 = lon_c[0]
    cl = lon_c[nlon - 1]
    k = np.floor((x - c0) / 360.0)
    ls = x - 360.0 * k
    if ls < c0:
        ls += 360.0
    if y < lat_c[0] or y > lat_c[nlat - 1]:
        return False, 0, 0, 0, 0.0, 0.0
    j = min(_last_le(lat_c, y), nlat - 2)
    ty = (y - lat_c[j]) / (lat_c[j + 1] - lat_c[j])
    if ls > cl:
        if not full_turn:
            return False, 0, 0, 0, 0.0, 0.0
        i = nlon - 1
        i1 = 0
        tx = (ls - cl) / ((c0 + 360.0) - cl)
    else:
        i = min(_last_le(lon_c, ls), nlon - 2)
        i1 = i + 1
        tx = (ls - lon_c[i]) / (lon_c[i1] - lon_c[i])
    return True, j, i, i1, tx, ty


@njit(cache=True)
def _bilinear_value(f00: float, f10: float, f01: float, f11: float, tx: float,
                    ty: float) -> float:
    """The bilinear blend of four corner values (NaN when any is NaN)."""
    if math.isnan(f00) or math.isnan(f10) or math.isnan(f01) or math.isnan(f11):
        return np.nan
    return (1.0 - ty) * ((1.0 - tx) * f00 + tx * f10) + ty * ((1.0 - tx) * f01 + tx * f11)


@njit(cache=True)
def _bilinear_at(data: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool,
                 x: float, y: float) -> float:
    """The bilinear value of ``data`` at one position (see :func:`bilinear`)."""
    ok, j, i, i1, tx, ty = _bilinear_cell(lon_c, lat_c, full_turn, x, y)
    if not ok:
        return np.nan
    return _bilinear_value(float(data[j, i]), float(data[j, i1]), float(data[j + 1, i]),
                           float(data[j + 1, i1]), tx, ty)


@njit(parallel=True, cache=True)
def _bilinear_kernel(data: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool,
                     lon: np.ndarray, lat: np.ndarray, mask: np.ndarray,
                     out: np.ndarray) -> None:
    """:func:`_bilinear_at` for every particle of ``mask``, NaN for the others."""
    for p in prange(lon.shape[0]):
        if mask[p]:
            out[p] = _bilinear_at(data, lon_c, lat_c, full_turn, lon[p], lat[p])
        else:
            out[p] = np.nan


def _positions(lon: Any, lat: Any,
               mask: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous float64 positions and a bool mask (all true without one), checked."""
    lon = np.ascontiguousarray(np.asarray(lon, dtype=np.float64).reshape(-1))
    lat = np.ascontiguousarray(np.asarray(lat, dtype=np.float64).reshape(-1))
    if lon.shape != lat.shape:
        raise ValueError(f"bilinear: lon has shape {lon.shape}, lat {lat.shape}; valid: "
                         "one position per particle in each")
    if mask is None:
        m = np.ones(lon.shape[0], dtype=np.bool_)
    else:
        m = np.ascontiguousarray(np.asarray(mask, dtype=np.bool_).reshape(-1))
        if m.shape != lon.shape:
            raise ValueError(f"bilinear: mask has shape {m.shape}, the positions "
                             f"{lon.shape}; valid: one flag per particle")
    return lon, lat, m


def bilinear(data2d: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool,
             lon: Any, lat: Any, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Bilinear interpolation between cell centres, particle by particle.

    Parameters
    ----------
    data2d : ndarray of float32 or float64, shape (nlat, nlon)
        Values at the cell centres, ``data2d[j, i]`` at ``(lon_c[i], lat_c[j])``.
    lon_c, lat_c : ndarray of float64
        Strictly increasing cell centres, at least two each.
    full_turn : bool
        The grid spans 360 degrees of longitude: the last column and the first
        are neighbours across the seam.
    lon, lat : array_like of float, shape (P,)
        Positions in degrees; any longitude branch.
    mask : ndarray of bool, shape (P,), optional
        The particles to evaluate (default: all).

    Returns
    -------
    ndarray of float64, shape (P,)
        NaN outside ``mask``, at a non-finite position, outside the hull of
        the centres, or where any of the four corners is NaN.

    Notes
    -----
    The longitude is moved to the grid's branch, ``k = floor((lon - lon_c[0])
    / 360)``, ``ls = lon - 360 k`` (plus 360 when it rounds below
    ``lon_c[0]``), so one point gives the same bits on every branch whose
    shift is exact.  With ``j`` the last row centre ``<= lat`` (at most
    ``nlat - 2``) and ``i`` the last column centre ``<= ls`` (at most
    ``nlon - 2``), or across the seam ``i = nlon - 1``, ``i + 1 -> 0`` with
    the gap ``(lon_c[0] + 360) - lon_c[-1]``::

        F = (1 - ty) ((1 - tx) f00 + tx f10) + ty ((1 - tx) f01 + tx f11)

    One compiled kernel per particle (no fast-math), the same expressions in
    the Python fallback.
    """
    lon, lat, m = _positions(lon, lat, mask)
    data = np.ascontiguousarray(data2d)
    if data.dtype not in (np.float32, np.float64):
        data = data.astype(np.float64)
    out = np.empty(lon.shape[0], dtype=np.float64)
    _bilinear_kernel(data, np.ascontiguousarray(lon_c, dtype=np.float64),
                     np.ascontiguousarray(lat_c, dtype=np.float64), bool(full_turn),
                     lon, lat, m, out)
    return out
