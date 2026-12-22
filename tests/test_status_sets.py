"""The status sets of ``kelp.core.particles``, ``in_set``, and the boundary
outcomes of ``kelp.api.preflight``.

Each test names the mutant of the source that turns it red.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from kelp.api.preflight import Boundaries, Outcome
from kelp.core.particles import (COASTAL_STATUSES, COLUMN_STATUSES, IMMOBILE_STATUSES,
                                 MOBILE_STATUSES, MODULE_STATUSES, TERMINAL_STATUSES,
                                 ParticleStatus, in_set)

SETS = {
    "MOBILE_STATUSES": MOBILE_STATUSES,
    "COLUMN_STATUSES": COLUMN_STATUSES,
    "COASTAL_STATUSES": COASTAL_STATUSES,
    "IMMOBILE_STATUSES": IMMOBILE_STATUSES,
    "TERMINAL_STATUSES": TERMINAL_STATUSES,
    "MODULE_STATUSES": MODULE_STATUSES,
}


def test_sets_exact():
    """The six tuples hold exactly these codes, as Python ``int``.
    Mutant: ``SURFACED`` missing from ``MOBILE_STATUSES``."""
    assert MOBILE_STATUSES == (1, 6)
    assert COLUMN_STATUSES == (1,)
    assert COASTAL_STATUSES == (1, 6)
    assert IMMOBILE_STATUSES == (2, 7)
    assert TERMINAL_STATUSES == (3, 5, 8)
    assert MODULE_STATUSES == (6, 7, 8)
    for name, codes in SETS.items():
        assert type(codes) is tuple, name
        for c in codes:
            assert type(c) is int, (name, c)
    assert MOBILE_STATUSES == (int(ParticleStatus.ALIVE), int(ParticleStatus.SURFACED))
    assert TERMINAL_STATUSES == (int(ParticleStatus.OUTSIDE), int(ParticleStatus.EXPIRED),
                                 int(ParticleStatus.RETIRED))


@pytest.mark.parametrize("dtype", [np.int32, np.int8])
def test_in_set_matches_isin(dtype):
    """On every code 0-8 (1-D and 2-D), ``in_set`` equals ``np.isin``, is a
    ``bool`` array and is a fresh array.
    Mutant: ``in_set`` returns ``status == codes[0]``."""
    flat = np.arange(9, dtype=dtype)
    grid = np.array([[0, 1, 2], [6, 7, 8], [3, 4, 5]], dtype=dtype)
    for name, codes in SETS.items():
        for status in (flat, grid):
            got = in_set(status, codes)
            assert got.dtype == np.bool_, name
            assert got.shape == status.shape, name
            np.testing.assert_array_equal(got, np.isin(status, codes), err_msg=name)
            again = in_set(status, codes)
            got[...] = ~got
            np.testing.assert_array_equal(in_set(status, codes), again, err_msg=name)
            assert not np.shares_memory(got, status)


def test_in_set_one_code_is_fresh():
    """A one-code set still gives a new array (writing to it changes neither the
    status nor a second result). Mutant: a cached result returned."""
    status = np.array([1, 2, 1], dtype=np.int32)
    first = in_set(status, COLUMN_STATUSES)
    first[:] = False
    np.testing.assert_array_equal(in_set(status, COLUMN_STATUSES), [True, False, True])
    np.testing.assert_array_equal(status, [1, 2, 1])


def test_in_set_equals_alive_without_module_statuses():
    """On statuses 1-5 only, the mobile and the coastal set equal ``status == 1``
    element for element. Mutant: ``BEACHED`` added to the mobile set."""
    rng = np.random.default_rng(3)
    for dtype in (np.int32, np.int8):
        s = rng.integers(1, 6, size=200).astype(dtype)
        s[:5] = [1, 2, 3, 4, 5]
        for codes in (MOBILE_STATUSES, COASTAL_STATUSES):
            np.testing.assert_array_equal(in_set(s, codes), s == ParticleStatus.ALIVE)


def test_outcome_and_boundaries():
    """Values 0-3 in this order, each fits ``uint8``; ``Boundaries()`` holds
    ``CLAMP_ALIVE`` twice and is frozen. Mutant: ``TO_SETTLED = 3``."""
    assert [(m.name, int(m)) for m in Outcome] == [
        ("CLAMP_ALIVE", 0), ("TO_SURFACED", 1), ("TO_SETTLED", 2), ("TO_RETIRED", 3)]
    for m in Outcome:
        assert np.uint8(m) == int(m)
        assert 0 <= int(m) <= np.iinfo(np.uint8).max
    b = Boundaries()
    assert b.surface is Outcome.CLAMP_ALIVE and b.bottom is Outcome.CLAMP_ALIVE
    assert Boundaries(surface=Outcome.TO_SURFACED).bottom is Outcome.CLAMP_ALIVE
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.surface = Outcome.TO_SURFACED
    with pytest.raises(dataclasses.FrozenInstanceError):
        b.bottom = Outcome.TO_SETTLED
