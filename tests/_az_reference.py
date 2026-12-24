"""One vertical kick in a field ``A_z``, written from its rule in plain Python.

Of ``kelp`` only the random numbers are used.  The whole part of the column between two
interfaces without mixing is laid out in ``s = int dz / sqrt(2 A)``, a depth is found from its
``s`` by bisection, the density of the proposal is the sum of all images of its unfolded mean.
"""
import math

import numpy as np

from kelp.numerics.diffusion import (_philox_uint64, _standard_normal,
                                     _uint64_to_two_uniforms)

#: the largest drift of a kick in standard deviations of its normal
DRIFT_MAX = 0.35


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


def density(x, y, L, v):
    """The density at ``y`` of the normal around ``x`` (any number) folded into ``[0, L]``."""
    n = int((5.0 * math.sqrt(v) + abs(x)) / L) + 2
    return math.fsum(math.exp(-(sign * y - x + 2 * k * L) ** 2 / (2.0 * v))
                     for k in range(-n, n + 1) for sign in (1, -1)) / math.sqrt(2.0 * math.pi * v)


def value_slope(az, edges, column, z, bed):
    """``A_z`` and its slope at depth ``z`` of the field ``az`` ``(K, N)``, linear between the
    interfaces ``edges``, not deeper than ``bed``; on an interface the layer above it."""
    z = min(z, bed)
    k = min(max(int(np.searchsorted(edges, z)) - 1, 0), len(edges) - 2)
    slope = (az[k + 1, column] - az[k, column]) / (edges[k + 1] - edges[k])
    return az[k, column] + slope * (z - edges[k]), slope


class Column:
    """The part of the column that holds ``z``: its ends are the surface, the bed or an interface
    with ``A <= 0``; on an interface the layer above it."""

    def __init__(self, z, edges, values, bed):
        depth = [e for e in edges if e < bed] + [bed]
        a = np.maximum(np.interp(depth, edges, values), 0.0)
        first = max(int(np.searchsorted(depth, z)) - 1, 0)
        last = first + 1
        while first > 0 and a[first] > 0.0:
            first -= 1
        while last < len(depth) - 1 and a[last] > 0.0:
            last += 1
        self.depth, self.a = depth[first:last + 1], a[first:last + 1]
        self.mixes = self.a.max() > 0.0
        if self.mixes:
            self.s = [0.0]
            for k in range(last - first):
                self.s.append(self.s[-1] + self.way(k, self.depth[k + 1]))

    def layer(self, z):
        return max(int(np.searchsorted(self.depth, z)) - 1, 0)

    def way(self, k, z):
        """``int dz / sqrt(2 A)`` from the upper end of layer ``k`` to ``z`` in it."""
        dz = z - self.depth[k]
        return math.sqrt(2.0) * dz / (math.sqrt(self.a[k]) + self.root(z)) if dz > 0.0 else 0.0

    def root(self, z):
        return math.sqrt(max(np.interp(z, self.depth, self.a), 0.0))

    def to_s(self, z):
        k = self.layer(z)
        return self.s[k] + self.way(k, z)

    def to_depth(self, s):
        lo, hi = self.depth[0], self.depth[-1]
        for _ in range(60):
            z = 0.5 * (lo + hi)
            lo, hi = (z, hi) if self.to_s(z) < s else (lo, z)
        return 0.5 * (lo + hi)

    def drift(self, z, h):
        """``h/2 d ln sqrt(2 A) / ds = h A' / (2 sqrt(2 A))`` within its limit."""
        k, most = self.layer(z), DRIFT_MAX * math.sqrt(h)
        slope = (self.a[k + 1] - self.a[k]) / (self.depth[k + 1] - self.depth[k])
        root = self.root(z)
        free = h * slope / (2.0 * math.sqrt(2.0) * root) if root > 0.0 else slope * math.inf
        return min(max(free, -most), most) if slope != 0.0 else 0.0


def kick(z, edges, values, bed, h, xi, u):
    """The depth after the kick; ``edges``, ``values``: the interfaces and ``A_z``."""
    column = Column(z, edges, values, bed)
    if not column.mixes:
        return z
    s, L = column.to_s(z), column.s[-1]
    mean = s + column.drift(z, h)
    s_new = fold(mean + math.sqrt(h) * xi, 0.0, L)
    new = column.to_depth(s_new)
    there = column.root(z) * density(mean, s_new, L, h)
    back = column.root(new) * density(s_new + column.drift(new, h), s, L, h)
    return new if u * there < back else z


def kicks(z, edges, values, bed, h, *, n=1, first=0, **key):
    """The depths of particles ``first``, ``first + 1``, ... after ``n`` sub-steps of ``h``."""
    out = np.array(z, dtype=float)
    for i in range(out.size):
        for k in range(n):
            out[i] = kick(out[i], edges, values, bed, h, *draws(first + i, sub=k, **key))
    return out
