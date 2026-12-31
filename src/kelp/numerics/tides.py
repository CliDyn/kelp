"""Tidal currents from harmonic constants: the factors in time and the sum at the particles.

A harmonic constant is the complex number ``Z = A exp(-i G)`` of an amplitude ``A`` and a
Greenwich phase lag ``G``.  A component of the current at the instant ``t`` is the sum over
the constituents::

    u(x, t) = sum_k Re[Z_k(x) F_k(t)],      F_k = f_k exp(i (V_k + u_k))

**The factors** (:func:`time_factors`).  ``V_k`` is the argument of the constituent: a sum of
whole multiples of the mean solar hour angle ``T = 15 deg/h UT`` (from midnight) and of the mean
longitudes of the Moon ``s``, of the Sun ``h``, of the lunar perigee ``p`` and of the solar perigee ``p1``,
plus quarter turns (:data:`CONSTITUENTS`).  ``f_k`` and ``u_k`` are the nodal corrections, which follow the lunar
node over 18.6 years.  Arguments and corrections are those of Schureman (1958); the mean
longitudes are the polynomials of Meeus (1998, Ch. 47).  All are taken at ``t`` itself.  The
difference between universal and terrestrial time (about a minute) is left out: it turns the
longitudes by less than 0.01 degrees.

**The sum** (:func:`harmonic_vector_stage`).  The factors are the same for all particles of a
stage; what differs is the constant at the particle: bilinear between the four nodes around it
and, near the coast, the weighted mean of those that have a value.  The complex constant is
interpolated, never the phase.

References
----------
Schureman, P. (1958): Manual of Harmonic Analysis and Prediction of Tides. U.S. Coast and
Geodetic Survey, Special Publication 98.
Meeus, J. (1998): Astronomical Algorithms, 2nd ed. Willmann-Bell.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Dict, Mapping, NamedTuple, Sequence, Tuple

import numpy as np

from .stream_sampling import _locate_point, _rotate_vector_point, _unrotate_point

try:
    from numba import get_num_threads, njit, prange
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator
    prange = range

    def get_num_threads():
        return 1

__all__ = ["CONSTITUENTS", "Constituent", "harmonic_has_value", "harmonic_vector_stage", "nearest_with_value",
           "power_law_share", "time_factors"]

#: degrees per day of the mean solar hour angle and of the mean longitudes s, h, p, p1
_RATES = (360.0, 481267.88123421 / 36525.0, (481267.88123421 - 445267.1114034) / 36525.0,
          4069.0137287 / 36525.0, 1.71946 / 36525.0)


class Constituent(NamedTuple):
    """A tidal constituent: the multiples of ``(T, s, h, p, p1)`` in its argument, the quarter
    turns added to it (degrees) and the rule of its nodal correction."""
    multiples: Tuple[int, int, int, int, int]
    offset: float
    nodal: str

    @property
    def speed(self) -> float:
        """Degrees per hour."""
        return sum(m * r for m, r in zip(self.multiples, _RATES)) / 24.0


#: name -> argument and nodal rule (Schureman 1958, Table 2, with T counted from midnight)
CONSTITUENTS: Mapping[str, Constituent] = MappingProxyType({
    "m2": Constituent((2, -2, 2, 0, 0), 0.0, "m2"),
    "s2": Constituent((2, 0, 0, 0, 0), 0.0, "none"),
    "n2": Constituent((2, -3, 2, 1, 0), 0.0, "m2"),
    "k2": Constituent((2, 0, 2, 0, 0), 0.0, "k2"),
    "k1": Constituent((1, 0, 1, 0, 0), 90.0, "k1"),
    "o1": Constituent((1, -2, 1, 0, 0), -90.0, "o1"),
    "p1": Constituent((1, 0, -1, 0, 0), -90.0, "none"),
    "q1": Constituent((1, -3, 1, 1, 0), -90.0, "o1"),
    "m4": Constituent((4, -4, 4, 0, 0), 0.0, "m4"),
    "mn4": Constituent((4, -5, 4, 1, 0), 0.0, "m4"),
    "ms4": Constituent((4, -2, 2, 0, 0), 0.0, "m2"),
    "2n2": Constituent((2, -4, 2, 2, 0), 0.0, "m2"),
    "mu2": Constituent((2, -4, 4, 0, 0), 0.0, "m2"),
    "nu2": Constituent((2, -3, 4, -1, 0), 0.0, "m2"),
    "l2": Constituent((2, -1, 2, -1, 0), 180.0, "l2"),
    "t2": Constituent((2, 0, -1, 0, 1), 0.0, "none"),
    "mf": Constituent((0, 2, 0, 0, 0), 0.0, "mf"),
    "mm": Constituent((0, 1, 0, -1, 0), 0.0, "mm"),
    "m6": Constituent((6, -6, 6, 0, 0), 0.0, "m6"),
    "m8": Constituent((8, -8, 8, 0, 0), 0.0, "m8"),
    "n4": Constituent((4, -6, 4, 2, 0), 0.0, "m4"),
    "mks2": Constituent((2, -2, 4, 0, 0), 0.0, "mk"),
    "eps2": Constituent((2, -5, 4, 1, 0), 0.0, "m2"),
    "la2": Constituent((2, -1, 0, 1, 0), 180.0, "m2"),
    "j1": Constituent((1, 1, 1, -1, 0), 90.0, "j1"),
    "s1": Constituent((1, 0, 0, 0, 0), 180.0, "none"),
    "r2": Constituent((2, 0, 1, 0, -1), 180.0, "none"),
    "s4": Constituent((4, 0, 0, 0, 0), 0.0, "none"),
    "ssa": Constituent((0, 0, 2, 0, 0), 0.0, "none"),
    "sa": Constituent((0, 0, 1, 0, -1), 0.0, "none"),
    "msf": Constituent((0, 2, -2, 0, 0), 0.0, "msf"),
    "mtm": Constituent((0, 3, 0, -1, 0), 0.0, "mf"),
    "msqm": Constituent((0, 4, -2, 0, 0), 0.0, "mf"),
    "m3": Constituent((3, -3, 3, 0, 0), 180.0, "m3"),
    "2q1": Constituent((1, -4, 1, 2, 0), -90.0, "o1"),
    "oo1": Constituent((1, 2, 1, 0, 0), 90.0, "oo1"),
})


def _mean_longitudes(n_j2000: float) -> Tuple[float, float, float, float, float]:
    """``(s, h, p, p1, N)`` in degrees: the mean longitudes of the Moon, the Sun, the lunar and the
    solar perigee and the ascending node, ``n_j2000`` days after 2000-01-01 12:00 (Meeus 1998, Ch. 47)."""
    c = n_j2000 / 36525.0
    s = 218.3164477 + (481267.88123421 - 0.0015786 * c) * c
    d = 297.8501921 + (445267.1114034 - 0.0018819 * c) * c
    p = 83.3532465 + (4069.0137287 - 0.0103200 * c) * c
    node = 125.0445479 + (-1934.1362891 + 0.0020754 * c) * c
    return s, s - d, p, 282.93735 + 1.71946 * c, node


def _nodal(node: float, perigee: float) -> Dict[str, Tuple[float, float]]:
    """rule -> ``(f, u)``, ``u`` in radians, for the longitudes of the lunar node and perigee in
    degrees (Schureman 1958: Eqs. 73-78, 149, 213-215, 224, 227, 232, 235)."""
    n = math.radians(node)
    n = math.atan2(math.sin(n), math.cos(n))                # -pi to pi: tan(N/2) below
    # the inclination I of the Moon's orbit to the equator, nu and xi
    incl = math.acos(0.9137 - 0.0357 * math.cos(n))
    half = math.tan(0.5 * n)
    a, b = math.atan(1.0188 * half), math.atan(0.6441 * half)
    nu, xi = a - b, n - a - b
    sin_i, sin_2i = math.sin(incl), math.sin(2.0 * incl)
    nu_1 = math.atan(sin_2i * math.sin(nu) / (sin_2i * math.cos(nu) + 0.3347))
    nu_2 = 0.5 * math.atan(sin_i ** 2 * math.sin(2.0 * nu)
                           / (sin_i ** 2 * math.cos(2.0 * nu) + 0.0727))
    m2 = (math.cos(0.5 * incl) ** 4 / 0.9154, 2.0 * (xi - nu))
    # L2 is two terms of nearly one speed, which the perigee turns against each other
    turn, tan2 = 2.0 * (math.radians(perigee) - xi), math.tan(0.5 * incl) ** 2
    beat = math.sqrt(1.0 - 12.0 * tan2 * math.cos(turn) + 36.0 * tan2 ** 2)
    lag = math.atan2(math.sin(turn), 1.0 / (6.0 * tan2) - math.cos(turn))
    k2 = (math.sqrt(19.0444 * sin_i ** 4 + 2.7702 * sin_i ** 2 * math.cos(2.0 * nu) + 0.0981), -2.0 * nu_2)
    return {
        "none": (1.0, 0.0),
        "m2": m2,
        "m3": (math.cos(0.5 * incl) ** 6 / 0.8758, 1.5 * m2[1]),
        "m4": (m2[0] ** 2, 2.0 * m2[1]),
        "m6": (m2[0] ** 3, 3.0 * m2[1]),
        "m8": (m2[0] ** 4, 4.0 * m2[1]),
        "mk": (m2[0] * k2[0], m2[1] + k2[1]),
        "msf": (m2[0], -m2[1]),
        "j1": (sin_2i / 0.7214, -nu),
        "oo1": (sin_i * math.sin(0.5 * incl) ** 2 / 0.01640, -2.0 * xi - nu),
        "l2": (m2[0] * beat, m2[1] - lag),
        "mm": ((2.0 / 3.0 - sin_i ** 2) / 0.5021, 0.0),
        "mf": (sin_i ** 2 / 0.1578, -2.0 * xi),
        "o1": (sin_i * math.cos(0.5 * incl) ** 2 / 0.3800, 2.0 * xi - nu),
        "k1": (math.sqrt(0.8965 * sin_2i ** 2 + 0.6001 * sin_2i * math.cos(nu) + 0.1006), -nu_1),
        "k2": k2,
    }


def power_law_share(height, depth):
    """The speed of a tidal current ``height`` m above the bed over its mean over the ``depth``, by the power law of
    Soulsby (1997): ``(height / (0.32 depth))**(1/7)`` in the lower half of the water, 1.07 above it."""
    x = np.asarray(height, dtype=np.float64) / np.asarray(depth, dtype=np.float64)
    return np.where(x < 0.5, (np.minimum(x, 0.5) / 0.32) ** (1.0 / 7.0), 1.07)


def time_factors(names: Sequence[str], n_j2000: float) -> np.ndarray:
    """``F_k = f_k exp(i (V_k + u_k))`` of the constituents at one instant.

    Parameters
    ----------
    names : sequence of str
        Keys of :data:`CONSTITUENTS`.
    n_j2000 : float
        Days since 2000-01-01 12:00 UT.

    Returns
    -------
    np.ndarray
        complex128, one per name.
    """
    n_j2000 = float(n_j2000)
    hour = 360.0 * ((n_j2000 + 0.5) % 1.0)
    s, h, p, p1, node = _mean_longitudes(n_j2000)
    nodal = _nodal(node, p)
    out = np.empty(len(names), dtype=np.complex128)
    for k, name in enumerate(names):
        c = CONSTITUENTS[name]
        f, u = nodal[c.nodal]
        v = sum(m * x for m, x in zip(c.multiples, (hour, s, h, p, p1))) + c.offset
        angle = math.radians(v % 360.0) + u
        out[k] = f * complex(math.cos(angle), math.sin(angle))
    return out


@njit(cache=True)
def _wet_weights(z, i, i1, j, j1, wx, wy):
    """The weights of the four corners ``(j, i), (j, i1), (j1, i), (j1, i1)``: 0 where the grid has
    no value, the others made to sum to 1; ``ok`` 0 when none with a weight has a value."""
    w00 = (1.0 - wy) * (1.0 - wx) if np.isfinite(z[j, i, 0]) else 0.0
    w01 = (1.0 - wy) * wx if np.isfinite(z[j, i1, 0]) else 0.0
    w10 = wy * (1.0 - wx) if np.isfinite(z[j1, i, 0]) else 0.0
    w11 = wy * wx if np.isfinite(z[j1, i1, 0]) else 0.0
    total = w00 + w01 + w10 + w11
    if not total > 1e-9:                    # rounding of a position on the line of dry corners
        return 0.0, 0.0, 0.0, 0.0, 0
    return w00 / total, w01 / total, w10 / total, w11 / total, 1


@njit(cache=True)
def _corner_sum(z, j, i, fr, fi):
    """``sum_k Re[Z_k F_k]`` at one node."""
    out = 0.0
    for k in range(fr.shape[0]):
        out += z[j, i, 2 * k] * fr[k] - z[j, i, 2 * k + 1] * fi[k]
    return out


def nearest_with_value(z, grid_lon, grid_lat) -> np.ndarray:
    """For every node of a grid the flat index (int32, ``(nlat, nlon)``) of the nearest one that has a value: itself where
    it has one, else by the distance on the sphere.  At least one node must have a value."""
    from scipy.spatial import cKDTree
    wet = np.isfinite(z[:, :, 0])
    out = np.arange(wet.size, dtype=np.int32).reshape(wet.shape)
    dry = np.flatnonzero(~wet)
    if not dry.size:
        return out
    # the nearest one lies beside a node without a value (or at the edge of the grid, where the circle of longitude may close)
    beside = np.zeros(wet.shape, dtype=bool)
    beside[:, [0, -1]] = beside[[0, -1]] = True
    beside[1:] |= ~wet[:-1]
    beside[:-1] |= ~wet[1:]
    beside[:, 1:] |= ~wet[:, :-1]
    beside[:, :-1] |= ~wet[:, 1:]
    coast = np.flatnonzero(wet & beside)
    lon, lat = np.radians(grid_lon), np.radians(grid_lat)

    def place(k):
        j, i = np.unravel_index(k, wet.shape)
        return np.stack([np.cos(lat[j]) * np.cos(lon[i]), np.cos(lat[j]) * np.sin(lon[i]), np.sin(lat[j])], axis=1)
    out.ravel()[dry] = coast[cKDTree(place(coast)).query(place(dry), workers=get_num_threads())[1]]
    return out


@njit(cache=True)
def _component_point(z, near, grid_lon, grid_lat, periodic, lo, la, fr, fi):
    """One component of the current at one geographic position: ``(value, ok)``.  ``near``: the node that
    stands for each corner where no corner has a value (:func:`nearest_with_value`), or of size 0."""
    i, i1, j, j1, wx, wy, ok = _locate_point(lo, la, grid_lon, grid_lat, periodic)
    if ok == 0:
        return 0.0, 0
    w00, w01, w10, w11, ok = _wet_weights(z, i, i1, j, j1, wx, wy)
    out = 0.0
    if ok == 0 and near.size > 0:
        nlon = z.shape[1]
        for jj, ii, w in ((j, i, (1.0 - wy) * (1.0 - wx)), (j, i1, (1.0 - wy) * wx),
                          (j1, i, wy * (1.0 - wx)), (j1, i1, wy * wx)):
            if w > 0.0:
                k = near[jj, ii]
                out += w * _corner_sum(z, k // nlon, k % nlon, fr, fi)
        return out, 1
    if w00 > 0.0:
        out += w00 * _corner_sum(z, j, i, fr, fi)
    if w01 > 0.0:
        out += w01 * _corner_sum(z, j, i1, fr, fi)
    if w10 > 0.0:
        out += w10 * _corner_sum(z, j1, i, fr, fi)
    if w11 > 0.0:
        out += w11 * _corner_sum(z, j1, i1, fr, fi)
    return out, ok


@njit(parallel=True, cache=True)
def harmonic_vector_stage(z_u, lon_u, lat_u, periodic_u, z_v, lon_v, lat_v, periodic_v,
                          fr, fi, lon, lat, sel, R, rotated, near_u, near_v):
    """The tidal current at the selected positions, in the tracking frame.

    Parameters
    ----------
    z_u, z_v : np.ndarray
        ``(nlat, nlon, 2 nc)`` float32: the real and the imaginary part of each harmonic
        constant of the east and of the north component, m/s; NaN = no value.
    lon_u, lat_u, lon_v, lat_v : np.ndarray
        float64 axes of the two grids, increasing, degrees.
    periodic_u, periodic_v : bool
        The grid goes round the circle of longitude.
    fr, fi : np.ndarray
        ``(nc,)`` float64: real and imaginary part of :func:`time_factors`.
    lon, lat : np.ndarray
        ``(n,)`` float64 positions in the tracking frame, degrees.
    sel : np.ndarray
        ``(n,)`` bool: the slots computed.
    R : np.ndarray
        ``(3, 3)`` float64 Euler matrix (read when ``rotated``).
    rotated : bool
    near_u, near_v : np.ndarray
        int32 ``(nlat, nlon)`` of :func:`nearest_with_value`: which node stands for one without a value where
        none of the four around the position has one; of size 0: no value there.

    Returns
    -------
    (u, v, ok)
        ``(n,)`` float64 each; 0 in all three where a component has no value and at the slots
        not selected.
    """
    n = lon.shape[0]
    u_out = np.zeros(n, dtype=np.float64)
    v_out = np.zeros(n, dtype=np.float64)
    ok_out = np.zeros(n, dtype=np.float64)
    for p in prange(n):
        if not sel[p]:
            continue
        lo = lon[p]
        la = lat[p]
        if rotated:
            lo, la = _unrotate_point(lo, la, R)
        ue, ok_e = _component_point(z_u, near_u, lon_u, lat_u, periodic_u, lo, la, fr, fi)
        vn, ok_n = _component_point(z_v, near_v, lon_v, lat_v, periodic_v, lo, la, fr, fi)
        if ok_e == 0 or ok_n == 0:
            continue
        if rotated:
            ue, vn = _rotate_vector_point(ue, vn, lo, la, R)
        u_out[p] = ue
        v_out[p] = vn
        ok_out[p] = 1.0
    return u_out, v_out, ok_out


@njit(cache=True)
def _has_value_point(z, grid_lon, grid_lat, periodic, lo, la):
    i, i1, j, j1, wx, wy, ok = _locate_point(lo, la, grid_lon, grid_lat, periodic)
    if ok == 0:
        return 0
    return _wet_weights(z, i, i1, j, j1, wx, wy)[4]


@njit(parallel=True, cache=True)
def harmonic_has_value(z_u, lon_u, lat_u, periodic_u, z_v, lon_v, lat_v, periodic_v,
                       lon, lat, sel, R, rotated):
    """Whether the atlas itself has a value (float64), without the sum: the ``ok`` of :func:`harmonic_vector_stage` with
    ``near_u``, ``near_v`` of size 0."""
    n = lon.shape[0]
    ok_out = np.zeros(n, dtype=np.float64)
    for p in prange(n):
        if not sel[p]:
            continue
        lo = lon[p]
        la = lat[p]
        if rotated:
            lo, la = _unrotate_point(lo, la, R)
        if (_has_value_point(z_u, lon_u, lat_u, periodic_u, lo, la) != 0
                and _has_value_point(z_v, lon_v, lat_v, periodic_v, lo, la) != 0):
            ok_out[p] = 1.0
    return ok_out
