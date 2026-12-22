"""The compiled pass of the dynamic statistics weights (``statistics.weights.property``).

:func:`quantise_dynamic` forms the integer weights ``q_p = rint(w_p / quantum)``
of one step from the values of a particle property.  It is the only compiled
code of the weights and is imported by ``StatisticsSet.begin`` alone, so that
``kelp info`` (:mod:`kelp.statistics.config`, :mod:`kelp.statistics.weights`)
imports no Numba.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False


def _quantise_loop(values, quantum, max_abs, q_out, flags):
    failed = 0
    for i in prange(values.shape[0]):
        v = values[i]
        if not np.isfinite(v) or abs(v) > max_abs:
            q_out[i] = 0
            flags[i] = 1
            failed += 1
        else:
            q_out[i] = np.int64(np.rint(v / quantum))
            flags[i] = 0
    return failed


def _quantise_numpy(values, quantum, max_abs, q_out, flags):
    """The pass without Numba: the same division, ``rint`` and cast per slot."""
    bad = ~(np.isfinite(values) & (np.abs(values) <= max_abs))
    q_out[:] = np.rint(np.where(bad, 0.0, values) / quantum).astype(np.int64)
    flags[:] = bad
    return int(np.count_nonzero(bad))


_quantise = (njit(parallel=True, cache=True)(_quantise_loop) if HAS_NUMBA
             else _quantise_numpy)


def quantise_dynamic(values: np.ndarray, quantum: float, max_abs: float, q_out: np.ndarray,
                     flags: np.ndarray) -> int:
    """Form ``q_out = rint(values / quantum)`` in place and flag what cannot be held.

    One division (correctly rounded), one ``rint`` (ties to even) and one cast
    per slot.  With ``rint(max_abs / quantum) < 2**53`` (the rule of
    ``statistics.weights.max``) every quotient of a passing slot rounds to an
    exact integer of float64, so the cast is exact and ``q`` depends on the
    bits of the value and of ``quantum`` alone.

    Parameters
    ----------
    values : numpy.ndarray
        float64 ``(P,)``, the property's value of every particle.
    quantum : float
        The value of one integer unit, > 0.
    max_abs : float
        The largest ``|value|`` accepted.
    q_out : numpy.ndarray
        int64 ``(P,)``, overwritten; 0 in a failing slot.
    flags : numpy.ndarray
        uint8 ``(P,)``, overwritten: 1 in a failing slot (a value that is not
        finite, or ``|value| > max_abs``), else 0.

    Returns
    -------
    int
        The number of failing slots.
    """
    return int(_quantise(np.ascontiguousarray(values, dtype=np.float64), float(quantum),
                         float(max_abs), q_out, flags))


__all__ = ["quantise_dynamic"]
