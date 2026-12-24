"""One vertical kick in a field ``A_z``, written from its rule in plain Python.

Of ``kelp`` only the random numbers are used; the profile, the fold, the variance and the
density of the proposal are this file's own (the density: all images, summed exactly).
"""
import math

import numpy as np

from kelp.numerics.diffusion import (_philox_uint64, _standard_normal,
                                     _uint64_to_two_uniforms)


def draws(pid, step=0, sub=0, seed=0, real=0):
    """The normal of the proposal and the uniform number of the acceptance."""
    key = [np.uint64(v) for v in (seed, real, pid, step)]
    xi = _standard_normal(*key, np.uint64((sub << 32) | 1))
    bits = np.uint64(_philox_uint64(*key, np.uint64((sub << 32) | 2)))
    return xi, _uint64_to_two_uniforms(bits)[0]


def fold(z, top, bed):
    while not top <= z <= bed:
        z = 2.0 * top - z if z < top else 2.0 * bed - z
    return z


def variance(z, edges, values, h):
    """``2 A h``, and beside a wall (``A <= 0`` at an end of the segment, above it on an
    interface) ``2 min(|A'| h, d)^2``, ``d`` the way to the end where ``A`` grows."""
    k = max(int(np.searchsorted(edges, z, side="left")) - 1, 0)
    slope = (values[k + 1] - values[k]) / (edges[k + 1] - edges[k])
    a = float(np.interp(z, edges[k:k + 2], values[k:k + 2]))
    if a < 0.0:
        return 0.0
    v = 2.0 * a * h
    if min(values[k], values[k + 1]) <= 0.0:
        v += 2.0 * min(abs(slope) * h, edges[k + 1] - z if slope > 0 else z - edges[k]) ** 2
    return v


def density(z, y, top, bed, v):
    """The density at ``y`` of the normal around ``z`` folded into ``[top, bed]``."""
    L, x, y = bed - top, z - top, y - top
    n = int(5.0 * math.sqrt(v) / L) + 2
    return math.fsum(math.exp(-(s * y - x + 2 * k * L) ** 2 / (2.0 * v))
                     for k in range(-n, n + 1) for s in (1, -1)) / math.sqrt(2.0 * math.pi * v)


def kick(z, edges, values, top, bed, h, xi, u):
    """``(proposal, depth after the kick)``; ``edges``, ``values``: the interfaces and ``A_z``."""
    v = variance(z, edges, values, h)
    y = fold(z + math.sqrt(v) * xi, top, bed)
    if v <= 0.0 or any(min(z, y) < e < max(z, y) and a <= 0.0 for e, a in zip(edges, values)):
        return y, z
    back = variance(y, edges, values, h)
    if back <= 0.0 or u * density(z, y, top, bed, v) >= density(y, z, top, bed, back):
        return y, z
    return y, y


def kicks(z, edges, values, top, bed, h, *, n=1, first=0, **key):
    """The depths of particles ``first``, ``first + 1``, ... after ``n`` sub-steps of ``h``."""
    out = np.array(z, dtype=float)
    for i in range(out.size):
        for k in range(n):
            out[i] = kick(out[i], edges, values, top, bed, h, *draws(first + i, sub=k, **key))[1]
    return out
