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

The two polynomials, their constants and the 75 coefficients ``V000`` ...
``V600`` are those of :mod:`kelp.api.seawater`, which the kernels of physics
modules call too.  They are transcribed from the Gibbs SeaWater (GSW)
Oceanographic Toolbox in C, GSW-C 3.05.0-3
(https://github.com/TEOS-10/GSW-C, functions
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

The module imports NumPy, Numba and ``kelp.api.seawater``.  Numba's on-disk
cache of the kernels below follows this file only: after an edit of the
polynomials in ``kelp/api/seawater.py`` delete the cached files.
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

from kelp.api.seawater import CP0, OFFSET, SFAC, SSO, UPS
from kelp.api.seawater import pot_enthalpy as _pot_enthalpy
from kelp.api.seawater import specvol_poly as _specvol_poly

__all__ = ["sigma2_teos10", "sigma2_teos10_ct_sa"]

P_REF = 2000.0                       # reference pressure of sigma2, dbar
_Z = P_REF * 1e-4                    # the pressure variable of gsw_specvol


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
