"""The acceptance of a horizontal kick with a varying diffusivity (Hastings 1970): the ratio against
the densities written out by hand, the balance between two places, the random number it takes.

Each test names the change of the source (mutant) that turns it red.
"""
import math

import numpy as np
import pytest

from kelp.numerics import diffusion as dif
from kelp.numerics.rng import CORE_COMPONENTS

#: (K at the start, K at the end, length of the kick in m, step in s)
CASES = [(100.0, 10.0, 300.0, 600.0), (10.0, 100.0, 300.0, 600.0), (3.0, 4.0, 60.0, 900.0),
         (250.0, 1.0, 20.0, 60.0), (1.0, 250.0, 500.0, 3600.0)]


def _density(k, r2, h):
    """The density (1/m2) of the end of a kick with the diffusivity ``k``: the solution of the
    equation of diffusion from a point in two dimensions."""
    return math.exp(-r2 / (4.0 * k * h)) / (4.0 * math.pi * k * h)


@pytest.mark.parametrize("k_x,k_y,r,h", CASES)
def test_the_ratio_is_that_of_the_densities(k_x, k_y, r, h):
    """Mutants, each red: ``k_y / k_x``; ``2 h`` for ``4 h``; the K of the start in both densities."""
    want = _density(k_y, r * r, h) / _density(k_x, r * r, h)
    assert dif.hastings_ratio(k_x, k_y, r * r, h) == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("k_x,k_y,r,h", CASES)
def test_as_many_go_as_come_back(k_x, k_y, r, h):
    """In an even cloud the flow from x to y is that from y to x, counted by the function itself.
    Mutant: every kick accepted."""
    n = 40_000
    done = [sum(dif.horizontal_kick_accepted(a, b, r * r, h, np.uint64(5), np.uint64(0), np.uint64(i),
                                             np.uint64(s)) for i in range(n)) / n
            for s, (a, b) in enumerate(((k_x, k_y), (k_y, k_x)))]
    there, back = _density(k_x, r * r, h), _density(k_y, r * r, h)
    assert max(done) == 1.0                              # one of the two ways is always open
    noise = 5.0 / math.sqrt(n) * max(there, back)
    assert there * done[0] == pytest.approx(back * done[1], abs=noise)
    if min(there, back) < 0.9 * max(there, back):
        assert abs(there - back) > noise                 # what the mutant gives


def test_no_kick_to_where_there_is_no_mixing():
    """Nothing leads back from K = 0, so nothing goes there.  Mutant: no test of ``K(y)``."""
    for k_y in (0.0, -1.0, math.nan):
        assert dif.hastings_ratio(5.0, k_y, 100.0, 60.0) == 0.0
        assert not any(dif.horizontal_kick_accepted(5.0, k_y, 0.0, 60.0, np.uint64(1), np.uint64(0),
                                                    np.uint64(i), np.uint64(0)) for i in range(100))


def test_one_diffusivity_accepts_every_kick():
    """Whatever the length: then the walk is that of ``uniform``.  Mutant: the exponent of the start
    alone."""
    for k in (1e-3, 7.3, 1e4):
        assert all(dif.hastings_ratio(k, k, r * r, 600.0) == 1.0 for r in (0.0, 1.0, 1e3, 1e5))


def test_the_random_number_is_its_own():
    """The key of the kick with the component 3.  Mutant: the component of the kick itself, whose
    number says how long the kick is."""
    assert CORE_COMPONENTS["horizontal_accept"] == dif.COMP_HORIZONTAL_ACCEPT == 3
    assert len(set(CORE_COMPONENTS.values())) == len(CORE_COMPONENTS)
    ratio = dif.hastings_ratio(100.0, 80.0, 9e5, 600.0)
    assert 0.2 < ratio < 0.8
    key = [np.uint64(v) for v in (7, 2)]
    for i in range(200):
        own = (*key, np.uint64(i), np.uint64(9))
        u, _ = dif._uint64_to_two_uniforms(np.uint64(dif._philox_uint64(*own, np.uint64(3))))
        assert dif.horizontal_kick_accepted(100.0, 80.0, 9e5, 600.0, *own) == (u < ratio)


def test_the_largest_value_and_the_first_that_is_none():
    """Only the wet layers of every column count, the last one included; one row stands for a whole
    column.  Mutant: ``range(first, last)``."""
    field = np.array([[1.0, 9.0, 2.0], [3.0, 4.0, 8.0], [5.0, 6.0, 7.0]])
    first, last = np.array([0, 1, 0]), np.array([2, 2, -1])
    assert dif.scan_kh(field, first, last) == (6.0, -1, -1)
    field[2, 1] = np.nan
    assert dif.scan_kh(field, first, last)[1:] == (2, 1)
    assert dif.scan_kh(np.array([[1.0, 4.0, np.inf]]), first, last) == (4.0, -1, -1)
