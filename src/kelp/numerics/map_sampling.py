"""Values of a longitude-latitude map at positions, and the least value around them.

A map (:class:`kelp.readers.maps.LonLatMap`) is sampled at the geographic position of a
particle:

- :func:`map_centre`: bilinear between the four surrounding cell centres, by the kernel of
  the statistics fields (``statistics/fields.py``);
- :func:`map_least`: the smallest value under a disc, which is the smallest of the centre
  value and of the cells whose centre lies within the radius (great-circle distance on the
  sphere of 111 120 m per degree).

A cell without a value is left out.  NaN where nothing is found.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.geometry import DEG2RAD, METERS_PER_DEG_LAT
from ..statistics.fields import _bilinear_at, _last_le, bilinear

try:
    from numba import njit, prange
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

__all__ = ["map_centre", "map_least"]


def map_centre(lonlat, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """The bilinear value of a map at each position; NaN outside the centres and next to a
    cell without a value.

    Parameters
    ----------
    lonlat : LonLatMap
    lon, lat : np.ndarray
        Geographic positions in degrees.
    """
    return bilinear(lonlat.data, lonlat.lon, lonlat.lat, lonlat.periodic,
                    np.ascontiguousarray(lon, dtype=np.float64),
                    np.ascontiguousarray(lat, dtype=np.float64))


@njit(cache=True)
def _least_of_row(row: np.ndarray, first: int, stop: int, least: float) -> float:
    """The smaller of ``least`` and the finite values of ``row[first:stop]``; NaN = none yet."""
    for i in range(first, stop):
        v = float(row[i])
        if not math.isnan(v) and not v >= least:
            least = v
    return least


@njit(cache=True)
def _least_at(data: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool,
              x: float, y: float, radius: float) -> float:
    """:func:`map_least` at one position, the radius in degrees of a great circle."""
    least = _bilinear_at(data, lon_c, lat_c, full_turn, x, y)
    if not (math.isfinite(x) and math.isfinite(y) and radius > 0.0):
        return least
    nlon = lon_c.shape[0]
    sin2 = math.sin(0.5 * min(radius, 180.0) * DEG2RAD) ** 2
    cos_y = math.cos(y * DEG2RAD)
    for j in range(max(_last_le(lat_c, y - radius), 0), _last_le(lat_c, y + radius) + 1):
        # the haversine of the longitudes the disc reaches on this row
        left = sin2 - math.sin(0.5 * (lat_c[j] - y) * DEG2RAD) ** 2
        if left < 0.0:
            continue
        room = cos_y * math.cos(lat_c[j] * DEG2RAD)
        if left >= room:                        # the whole row, also around a pole
            least = _least_of_row(data[j], 0, nlon, least)
            continue
        half = 2.0 * math.asin(math.sqrt(left / room)) / DEG2RAD
        west = lon_c[0] + (x - half - lon_c[0]) % 360.0
        east = west + 2.0 * half
        first = _last_le(lon_c, west)
        if first < 0 or lon_c[first] < west:
            first += 1
        least = _least_of_row(data[j], first, _last_le(lon_c, east) + 1, least)
        least = _least_of_row(data[j], 0, _last_le(lon_c, east - 360.0) + 1, least)
    return least


@njit(parallel=True, cache=True)
def _least_kernel(data: np.ndarray, lon_c: np.ndarray, lat_c: np.ndarray, full_turn: bool,
                  lon: np.ndarray, lat: np.ndarray, radius: np.ndarray,
                  out: np.ndarray) -> None:
    for p in prange(lon.shape[0]):
        out[p] = _least_at(data, lon_c, lat_c, full_turn, lon[p], lat[p], radius[p])


def map_least(lonlat, lon: np.ndarray, lat: np.ndarray, radius_m: np.ndarray) -> np.ndarray:
    """The least value of a map within ``radius_m`` of each position.

    Parameters
    ----------
    lonlat : LonLatMap
    lon, lat : np.ndarray
        Geographic positions in degrees.
    radius_m : np.ndarray
        The radius around each position (m); 0 gives :func:`map_centre`.

    Returns
    -------
    np.ndarray
        float64; NaN where neither the centre nor a cell within the radius has a value.
    """
    out = np.empty(len(lon), dtype=np.float64)
    _least_kernel(lonlat.data, lonlat.lon, lonlat.lat, lonlat.periodic,
                  np.ascontiguousarray(lon, dtype=np.float64),
                  np.ascontiguousarray(lat, dtype=np.float64),
                  np.ascontiguousarray(radius_m, dtype=np.float64) / METERS_PER_DEG_LAT, out)
    return out
