"""TEOS-10 potential density anomaly referenced to 2000 dbar (``sigma2``).

Two entry points, one per ``data.ts_convention`` of the run:

- ``sigma2_teos10(pt, sp)`` (``eos80``: potential temperature and practical
  salinity);
- ``sigma2_teos10_ct_sa(ct, sa)`` (``teos10``: Conservative Temperature and
  Absolute Salinity, taken as given): ``1 / gsw_specvol(SA, CT, 2000) -
  1000`` with the same 75-term polynomial and no conversion of the inputs.
  Fed Reference Salinity and the Conservative Temperature formed below, it
  gives the bits of ``sigma2_teos10``.

``sigma2_teos10(pt, sp)`` evaluates, per element and in float64,

- Reference Salinity ``SR = SP * (35.16504 / 35)`` in place of Absolute
  Salinity (the Absolute Salinity anomaly is set to zero);
- Conservative Temperature from potential temperature (reference pressure
  0 dbar), ``gsw_ct_from_pt``: the potential enthalpy polynomial divided by
  ``cp0``;
- ``sigma2 = 1 / gsw_specvol(SR, CT, 2000) - 1000`` with the 75-term
  polynomial for specific volume of Roquet et al. (2015).

The two polynomials, their constants and the 75 coefficients ``v000`` ...
``v600`` are transcribed from the Gibbs SeaWater (GSW) Oceanographic Toolbox
in C, GSW-C 3.05.0-3 (https://github.com/TEOS-10/GSW-C, functions
``gsw_ct_from_pt`` and ``gsw_specvol``, coefficients
``GSW_SPECVOL_COEFFICIENTS``; BSD 3-clause licence; http://www.teos-10.org),
operation for operation in the toolbox's
evaluation order: no fused multiply-add, no reassociation, no powers.  The
compiled kernel and the NumPy fallback call the same two polynomial functions,
so they give the same bits.  On one platform the result equals the toolbox's
bit for bit when the toolbox is built without fused multiply-add contraction;
a build with contraction differs by a few units in the last place
(< 1e-12 kg m-3).

Roquet, F., Madec, G., McDougall, T. J., Barker, P. M. (2015): Accurate
polynomial expressions for the density and specific volume of seawater using
the TEOS-10 standard.  Ocean Modelling 90, 29-43.

The polynomial is fitted inside the oceanographic funnel and is evaluated
outside it without a warning.  An element whose temperature or salinity is not
finite gives NaN, and so does any negative salinity (practical or Absolute),
also one so small that the toolbox's ``SFAC * SA`` underflows to -0.0 and
gives a finite value there.

Under ``NUMBA_DISABLE_JIT=1`` the public functions run the NumPy fallbacks (the
same bits), not the compiled kernels' loops element by element.

The module imports NumPy and Numba only.
"""
from __future__ import annotations

import math

import numpy as np

try:
    from numba import config as _numba_config
    from numba import njit, prange
    _HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    _HAVE_NUMBA = False
    _numba_config = None
    prange = range

__all__ = ["sigma2_teos10", "sigma2_teos10_ct_sa"]

# TEOS-10 constants (GSW_TEOS10_CONSTANTS).
SSO = 35.16504                       # Standard Ocean Reference Salinity, g/kg
UPS = SSO / 35.0                     # practical to reference salinity, g/kg
SFAC = 0.0248826675584615            # 1 / (40 * UPS)
OFFSET = 5.971840214030754e-1        # deltaS * SFAC with deltaS = 24
CP0 = 3991.86795711963               # J/(kg K)

P_REF = 2000.0                       # reference pressure of sigma2, dbar
_Z = P_REF * 1e-4                    # the pressure variable of gsw_specvol

# Coefficients of the 75-term specific volume polynomial (GSW_SPECVOL_COEFFICIENTS).
V000 = 1.0769995862e-3
V001 = -6.0799143809e-5
V002 = 9.9856169219e-6
V003 = -1.1309361437e-6
V004 = 1.0531153080e-7
V005 = -1.2647261286e-8
V006 = 1.9613503930e-9
V010 = -3.1038981976e-4
V011 = 2.4262468747e-5
V012 = -5.8484432984e-7
V013 = 3.6310188515e-7
V014 = -1.1147125423e-7
V020 = 6.6928067038e-4
V021 = -3.4792460974e-5
V022 = -4.8122251597e-6
V023 = 1.6746303780e-8
V030 = -8.5047933937e-4
V031 = 3.7470777305e-5
V032 = 4.9263106998e-6
V040 = 5.8086069943e-4
V041 = -1.7322218612e-5
V042 = -1.7811974727e-6
V050 = -2.1092370507e-4
V051 = 3.0927427253e-6
V060 = 3.1932457305e-5
V100 = -1.5649734675e-5
V101 = 1.8505765429e-5
V102 = -1.1736386731e-6
V103 = -3.6527006553e-7
V104 = 3.1454099902e-7
V110 = 3.5009599764e-5
V111 = -9.5677088156e-6
V112 = -5.5699154557e-6
V113 = -2.7295696237e-7
V120 = -4.3592678561e-5
V121 = 1.1100834765e-5
V122 = 5.4620748834e-6
V130 = 3.4532461828e-5
V131 = -9.8447117844e-6
V132 = -1.3544185627e-6
V140 = -1.1959409788e-5
V141 = 2.5909225260e-6
V150 = 1.3864594581e-6
V200 = 2.7762106484e-5
V201 = -1.1716606853e-5
V202 = 2.1305028740e-6
V203 = 2.8695905159e-7
V210 = -3.7435842344e-5
V211 = -2.3678308361e-7
V212 = 3.9137387080e-7
V220 = 3.5907822760e-5
V221 = 2.9283346295e-6
V222 = -6.5731104067e-7
V230 = -1.8698584187e-5
V231 = -4.8826139200e-7
V240 = 3.8595339244e-6
V300 = -1.6521159259e-5
V301 = 7.9279656173e-6
V302 = -4.6132540037e-7
V310 = 2.4141479483e-5
V311 = -3.4558773655e-6
V312 = 7.7618888092e-9
V320 = -1.4353633048e-5
V321 = 3.1655306078e-7
V330 = 2.2863324556e-6
V400 = 6.9111322702e-6
V401 = -3.4102187482e-6
V402 = -6.3352916514e-8
V410 = -8.7595873154e-6
V411 = 1.2956717783e-6
V420 = 4.3703680598e-6
V500 = -8.0539615540e-7
V501 = 5.0736766814e-7
V510 = -3.3052758900e-7
V600 = 2.0543094268e-7


def _pot_enthalpy(x2, x, y):
    """Potential enthalpy polynomial of ``gsw_ct_from_pt`` (times ``CP0``).

    ``x2 = SFAC * SA``, ``x = sqrt(x2)``, ``y = pt * 0.025``.  Arithmetic only,
    so it serves NumPy arrays, Python scalars and the compiled kernel alike.
    """
    return (61.01362420681071 + y*(168776.46138048015 + y*(-2735.2785605119625 + y*(2574.2164453821433
        + y*(-1536.6644434977543 + y*(545.7340497931629 + (-50.91091728474331 - 18.30489878927802*y)*y)))))
        + x2*(268.5520265845071 + y*(-12019.028203559312 + y*(3734.858026725145 + y*(-2046.7671145057618
        + y*(465.28655623826234 + (-0.6370820302376359 - 10.650848542359153*y)*y))))
        + x*(937.2099110620707 + y*(588.1802812170108 + y*(248.39476522971285 + (-3.871557904936333
        - 2.6268019854268356*y)*y)) + x*(-1687.914374187449 + x*(246.9598888781377 + x*(123.59576582457964
        - 48.5891069025409*x)) + y*(936.3206544460336 + y*(-942.7827304544439 + y*(369.4389437509002
        + (-33.83664947895248 - 9.987880382780322*y)*y)))))))


def _specvol_poly(xs, ys, z):
    """Specific volume polynomial of ``gsw_specvol`` (m3 kg-1).

    ``xs = sqrt(SFAC * SA + OFFSET)``, ``ys = CT * 0.025``, ``z = p * 1e-4``.
    Arithmetic only, as :func:`_pot_enthalpy`.
    """
    return (V000 + xs*(V010 + xs*(V020 + xs*(V030 + xs*(V040 + xs*(V050 + V060*xs))))) + ys*(V100 + xs*(V110
        + xs*(V120 + xs*(V130 + xs*(V140 + V150*xs)))) + ys*(V200 + xs*(V210 + xs*(V220 + xs*(V230 + V240*xs)))
        + ys*(V300 + xs*(V310 + xs*(V320 + V330*xs)) + ys*(V400 + xs*(V410 + V420*xs) + ys*(V500 + V510*xs
        + V600*ys))))) + z*(V001 + xs*(V011 + xs*(V021 + xs*(V031 + xs*(V041 + V051*xs)))) + ys*(V101 + xs*(V111
        + xs*(V121 + xs*(V131 + V141*xs))) + ys*(V201 + xs*(V211 + xs*(V221 + V231*xs)) + ys*(V301 + xs*(V311
        + V321*xs) + ys*(V401 + V411*xs + V501*ys)))) + z*(V002 + xs*(V012 + xs*(V022 + xs*(V032 + V042*xs)))
        + ys*(V102 + xs*(V112 + xs*(V122 + V132*xs)) + ys*(V202 + xs*(V212 + V222*xs) + ys*(V302 + V312*xs
        + V402*ys))) + z*(V003 + xs*(V013 + V023*xs) + ys*(V103 + V113*xs + V203*ys) + z*(V004 + V014*xs
        + V104*ys + z*(V005 + V006*z))))))


def _ct_from_pt(sa, pt):
    """Conservative Temperature (degC) from Absolute Salinity (g/kg) and
    potential temperature (degC, 0 dbar), ``gsw_ct_from_pt``; NumPy arrays or
    scalars, ``sa >= 0``."""
    x2 = SFAC * sa
    x = np.sqrt(x2)
    y = pt * 0.025
    return _pot_enthalpy(x2, x, y) / CP0


def _sigma2_numpy(pt: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """NumPy evaluation of :func:`sigma2_teos10` on float64 arrays of one shape."""
    pt = np.asarray(pt, dtype=np.float64)
    sp = np.asarray(sp, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(pt) & np.isfinite(sp) & ~(sp < 0.0)
        t = np.where(ok, pt, 0.0)
        s = np.where(ok, sp, 0.0)
        sa = s * UPS
        x2 = SFAC * sa
        ct = _pot_enthalpy(x2, np.sqrt(x2), t * 0.025) / CP0
        xs = np.sqrt(SFAC * sa + OFFSET)
        value = 1.0 / _specvol_poly(xs, ct * 0.025, _Z) - 1000.0
        return np.where(ok, value, np.nan)


def _sigma2_ct_sa_numpy(ct: np.ndarray, sa: np.ndarray) -> np.ndarray:
    """NumPy evaluation of :func:`sigma2_teos10_ct_sa` on float64 arrays of one shape."""
    ct = np.asarray(ct, dtype=np.float64)
    sa = np.asarray(sa, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(ct) & np.isfinite(sa) & ~(sa < 0.0)
        t = np.where(ok, ct, 0.0)
        a = np.where(ok, sa, 0.0)
        xs = np.sqrt(SFAC * a + OFFSET)
        value = 1.0 / _specvol_poly(xs, t * 0.025, _Z) - 1000.0
        return np.where(ok, value, np.nan)


if _HAVE_NUMBA:
    _pot_enthalpy_nb = njit(cache=True)(_pot_enthalpy)
    _specvol_poly_nb = njit(cache=True)(_specvol_poly)

    @njit(parallel=True, cache=True)
    def _sigma2_kernel(pt, sp, out):  # pragma: no cover - compiled
        for i in prange(pt.shape[0]):
            t = pt[i]
            s = sp[i]
            if (not math.isfinite(t)) or (not math.isfinite(s)) or s < 0.0:
                out[i] = np.nan
            else:
                sa = s * UPS
                x2 = SFAC * sa
                ct = _pot_enthalpy_nb(x2, math.sqrt(x2), t * 0.025) / CP0
                xs = math.sqrt(SFAC * sa + OFFSET)
                out[i] = 1.0 / _specvol_poly_nb(xs, ct * 0.025, _Z) - 1000.0

    @njit(parallel=True, cache=True)
    def _sigma2_ct_sa_kernel(ct, sa, out):  # pragma: no cover - compiled
        for i in prange(ct.shape[0]):
            t = ct[i]
            a = sa[i]
            if (not math.isfinite(t)) or (not math.isfinite(a)) or a < 0.0:
                out[i] = np.nan
            else:
                xs = math.sqrt(SFAC * a + OFFSET)
                out[i] = 1.0 / _specvol_poly_nb(xs, t * 0.025, _Z) - 1000.0
else:  # pragma: no cover
    def _sigma2_kernel(pt, sp, out):
        out[:] = _sigma2_numpy(pt, sp)

    def _sigma2_ct_sa_kernel(ct, sa, out):
        out[:] = _sigma2_ct_sa_numpy(ct, sa)


def sigma2_teos10(pt: np.ndarray, sp: np.ndarray) -> np.ndarray:
    """TEOS-10 potential density anomaly at 2000 dbar (kg m-3).

    Parameters
    ----------
    pt : ndarray
        Potential temperature referenced to 0 dbar (degC).
    sp : ndarray
        Practical salinity, of the shape of ``pt``.  Reference Salinity
        ``SP * 35.16504 / 35`` stands in for Absolute Salinity.

    Returns
    -------
    ndarray
        float64 of the shape of ``pt``: ``1 / v(SR, CT, 2000 dbar) - 1000``
        with ``CT`` Conservative Temperature from ``pt`` and ``v`` the 75-term
        specific volume polynomial.  NaN where an input is not finite or the
        salinity is negative (any ``SP < 0``).

    Raises
    ------
    ValueError
        When the two shapes differ.
    """
    pt = np.asarray(pt, dtype=np.float64)
    sp = np.asarray(sp, dtype=np.float64)
    if pt.shape != sp.shape:
        raise ValueError(
            f"sigma2_teos10: pt and sp must have one shape; got {pt.shape} and {sp.shape}")
    if not _HAVE_NUMBA or _numba_config.DISABLE_JIT:
        return _sigma2_numpy(pt, sp)
    out = np.empty(pt.size, dtype=np.float64)
    if pt.size:
        _sigma2_kernel(np.ascontiguousarray(pt.ravel()), np.ascontiguousarray(sp.ravel()), out)
    return out.reshape(pt.shape)


def sigma2_teos10_ct_sa(ct: np.ndarray, sa: np.ndarray) -> np.ndarray:
    """TEOS-10 potential density anomaly at 2000 dbar (kg m-3) of Conservative
    Temperature and Absolute Salinity, taken as given.

    The run's derived densities use it under ``data.ts_convention: teos10``;
    :func:`sigma2_teos10` serves ``eos80``.

    Parameters
    ----------
    ct : ndarray
        Conservative Temperature (degC).
    sa : ndarray
        Absolute Salinity (g/kg), of the shape of ``ct``.

    Returns
    -------
    ndarray
        float64 of the shape of ``ct``: ``1 / v(SA, CT, 2000 dbar) - 1000``
        with ``v`` the 75-term specific volume polynomial (the polynomial of
        :func:`sigma2_teos10`, without its two conversions).  NaN where an
        input is not finite or the salinity is negative (any ``SA < 0``).

    Raises
    ------
    ValueError
        When the two shapes differ.
    """
    ct = np.asarray(ct, dtype=np.float64)
    sa = np.asarray(sa, dtype=np.float64)
    if ct.shape != sa.shape:
        raise ValueError(
            f"sigma2_teos10_ct_sa: ct and sa must have one shape; got {ct.shape} and {sa.shape}")
    if not _HAVE_NUMBA or _numba_config.DISABLE_JIT:
        return _sigma2_ct_sa_numpy(ct, sa)
    out = np.empty(ct.size, dtype=np.float64)
    if ct.size:
        _sigma2_ct_sa_kernel(np.ascontiguousarray(ct.ravel()), np.ascontiguousarray(sa.ravel()), out)
    return out.reshape(ct.shape)
