"""Particle hash and hash-based subsampling for in-run statistics.

The hash mixes a purpose constant, a seed, the job key and the global particle
index with SplitMix64 in unsigned 64-bit arithmetic::

    h(purpose, seed, job, id) = splitmix64(
        splitmix64(seed) ^ splitmix64(job + 1) ^ purpose ^ id
    )

It depends on nothing else: not on the shard layout, the leg cuts, the
realization or the thread count.  Subsampling at fraction ``p`` compares each
64-bit unsigned hash against the exact integer threshold
``int(Fraction(p) * 2**64)`` as unsigned 64-bit integers (never in float64).
"""
from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional, Union

import numpy as np
from numpy.typing import ArrayLike

try:
    from numba import njit, prange
    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    prange = range

__all__ = ["PURPOSE_CLASS", "PURPOSE_STREAM", "PURPOSE_TRAJECTORIES", "splitmix64",
           "particle_hash", "sample_threshold", "below", "hash_sampled", "hash_classes"]

#: Purpose constant for hash-assigned particle classes (``statistics.classes``).
PURPOSE_CLASS = 0x6B656C705F636C73
#: Purpose constant for the exploratory stream subsample of ``field_events``.
PURPOSE_STREAM = 0x6B656C705F737472
#: Purpose constant for the trajectory subsample (``statistics.trajectories``).
PURPOSE_TRAJECTORIES = 0x6B656C705F74726A

_MASK64 = 0xFFFFFFFFFFFFFFFF
_C0 = 0x9E3779B97F4A7C15
_C1 = 0xBF58476D1CE4E5B9
_C2 = 0x94D049BB133111EB
_U64_C0 = np.uint64(_C0)
_U64_C1 = np.uint64(_C1)
_U64_C2 = np.uint64(_C2)
_U64_30 = np.uint64(30)
_U64_27 = np.uint64(27)
_U64_31 = np.uint64(31)


def _splitmix64_scalar(x: int) -> int:
    z = (int(x) + _C0) & _MASK64
    z = ((z ^ (z >> 30)) * _C1) & _MASK64
    z = ((z ^ (z >> 27)) * _C2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


@njit(parallel=True, cache=True)
def _splitmix64_kernel(x: np.ndarray, out: np.ndarray) -> None:  # pragma: no cover - compiled
    c0 = np.uint64(0x9E3779B97F4A7C15)
    c1 = np.uint64(0xBF58476D1CE4E5B9)
    c2 = np.uint64(0x94D049BB133111EB)
    s30 = np.uint64(30)
    s27 = np.uint64(27)
    s31 = np.uint64(31)
    for i in prange(x.shape[0]):
        z = x[i] + c0
        z = (z ^ (z >> s30)) * c1
        z = (z ^ (z >> s27)) * c2
        out[i] = z ^ (z >> s31)


def _splitmix64_numpy(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x + _U64_C0
        z = (z ^ (z >> _U64_30)) * _U64_C1
        z = (z ^ (z >> _U64_27)) * _U64_C2
        return z ^ (z >> _U64_31)


def splitmix64(x: Union[int, np.integer, ArrayLike]) -> Union[np.uint64, np.ndarray]:
    """SplitMix64 finalizer in unsigned 64-bit arithmetic.

    Parameters
    ----------
    x : int, numpy.integer or array_like
        Unsigned 64-bit integer(s).

    Returns
    -------
    numpy.uint64 or numpy.ndarray of uint64
        Scalar for a scalar input, an array of the input's shape otherwise.
    """
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return np.uint64(_splitmix64_scalar(int(x)))
    arr = np.asarray(x, dtype=np.uint64)
    if arr.ndim == 0:
        return np.uint64(_splitmix64_scalar(int(arr)))
    flat = np.ascontiguousarray(arr.reshape(-1), dtype=np.uint64)
    if HAS_NUMBA:
        out = np.empty_like(flat)
        _splitmix64_kernel(flat, out)
    else:  # pragma: no cover
        out = _splitmix64_numpy(flat)
    return out.reshape(arr.shape)


def particle_hash(purpose: int, seed: int, job: int, ids: ArrayLike) -> np.ndarray:
    """Unsigned 64-bit hash of global particle indices ``ids``.

    Parameters
    ----------
    purpose : int
        Fixed 64-bit purpose constant (e.g. :data:`PURPOSE_STREAM`).
    seed : int
        Non-negative integer seed.
    job : int
        Non-negative job key (``statistics.job``).
    ids : array_like of int
        Global particle indices (``particle_offset + i``).

    Returns
    -------
    numpy.ndarray of uint64
        One 64-bit hash per particle, with the shape of ``ids``.
    """
    arr = np.asarray(ids)
    if np.issubdtype(arr.dtype, np.signedinteger) and arr.size and int(arr.min()) < 0:
        raise ValueError("particle_hash: particle ids must be >= 0")
    mix = (_splitmix64_scalar(int(seed))
           ^ _splitmix64_scalar(int(job) + 1)
           ^ (int(purpose) & _MASK64))
    u = np.asarray(arr, dtype=np.uint64)
    return splitmix64(np.uint64(mix) ^ u)


def sample_threshold(p: float) -> int:
    """Exact integer threshold ``int(Fraction(p) * 2**64)`` for fraction ``p``.

    Parameters
    ----------
    p : float
        Sampling fraction with ``0 < p <= 1``.

    Returns
    -------
    int
        Python integer in ``[0, 2**64]`` (at most ``2**64 - 1`` for ``p < 1``).
    """
    pf = float(p)
    if not (math.isfinite(pf) and 0.0 < pf <= 1.0):
        raise ValueError(f"sample_threshold: p must be a finite number with 0 < p <= 1, "
                         f"got {p!r}")
    return int(Fraction(pf) * (1 << 64))


def below(hashes: ArrayLike, threshold: int) -> np.ndarray:
    """Boolean mask ``hashes < threshold`` in exact unsigned 64-bit arithmetic.

    Parameters
    ----------
    hashes : array_like of uint64
    threshold : int
        Integer threshold from :func:`sample_threshold`.

    Returns
    -------
    numpy.ndarray of bool
    """
    h = np.asarray(hashes, dtype=np.uint64)
    t = int(threshold)
    if t <= 0:
        return np.zeros(h.shape, dtype=np.bool_)
    if t >= (1 << 64):
        return np.ones(h.shape, dtype=np.bool_)
    return h < np.uint64(t)


def hash_sampled(purpose: int, seed: Optional[int], job: int, ids: ArrayLike,
                 p: float) -> np.ndarray:
    """Boolean mask of the particles selected by a hash subsample of fraction ``p``.

    For ``p == 1.0`` every particle is selected without hashing (``seed`` may
    be ``None``).  Otherwise a particle is selected when
    ``particle_hash(purpose, seed, job, id) < sample_threshold(p)``.
    """
    pf = float(p)
    if not (math.isfinite(pf) and 0.0 < pf <= 1.0):
        raise ValueError(f"hash_sampled: p must be a finite number with 0 < p <= 1, got {p!r}")
    arr = np.asarray(ids)
    if pf == 1.0:
        return np.ones(arr.shape, dtype=np.bool_)
    if seed is None:
        raise ValueError("hash_sampled: seed is required when p < 1")
    return below(particle_hash(purpose, int(seed), int(job), arr), sample_threshold(pf))


def hash_classes(seed: int, job: int, ids: ArrayLike, count: int) -> np.ndarray:
    """Hash-assigned particle class in ``0 .. count - 1`` as uint8.

    Parameters
    ----------
    seed : int
        Non-negative integer seed (``statistics.classes.seed``).
    job : int
        Non-negative job key (``statistics.job``).
    ids : array_like of int
        Global particle indices (``particle_offset + i``).
    count : int
        Number of classes ``K`` (``2 <= K <= 64``).

    Returns
    -------
    numpy.ndarray of uint8
        Contiguous array of class indices ``particle_hash(...) % count``,
        with the shape of ``ids``.
    """
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError(f"hash_classes: count must be an integer in 2..64, got {count!r}")
    k = int(count)
    if not (2 <= k <= 64):
        raise ValueError(f"hash_classes: count must be an integer in 2..64, got {count!r}")
    h = particle_hash(PURPOSE_CLASS, int(seed), int(job), ids)
    return np.ascontiguousarray((h % np.uint64(k)).astype(np.uint8))
