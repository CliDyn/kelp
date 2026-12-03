"""Particle hash and hash-based subsampling for in-run statistics.

The hash mixes a purpose constant, a seed, the job key and the global particle
index with SplitMix64 in unsigned 64-bit arithmetic, independent of sharding,
legs or thread count.  Subsampling compares the 64-bit unsigned hash against
the exact integer threshold ``int(Fraction(p) * 2**64)``.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from kelp.statistics.hashing import (PURPOSE_STREAM, below, hash_sampled, particle_hash,
                                     sample_threshold, splitmix64)


def test_hash_vectors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert int(splitmix64(np.uint64(0))) == 0xE220A8397B1DCDAF
        assert int(splitmix64(np.uint64(1))) == 0x910A2DEC89025CC1
        # array form equals the scalar form
        arr = splitmix64(np.array([0, 1], dtype=np.uint64))
        assert arr.dtype == np.uint64
        assert arr.tolist() == [0xE220A8397B1DCDAF, 0x910A2DEC89025CC1]

        p_const = PURPOSE_STREAM

        def h(purpose, seed, job, pid):
            out = particle_hash(purpose, seed, job, np.array([pid], dtype=np.int64))
            assert out.dtype == np.uint64
            return int(out[0])

        assert h(p_const, 0, 0, 0) == 0x2B3CD0FE6C2ACBCB
        assert h(p_const, 7, 0, 0) == 0xDB2D83E5E1C17593
        assert h(p_const, 7, 0, 1) == 0xC9729504FD1FA420
        assert h(p_const, 7, 3, 1) == 0x799DA5A323581517
        assert h(p_const, 20261203, 0, 4999999) == 0x030F406EC8FEA32A
        assert h(0, 7, 0, 1) == 0x20E7618F4B11E02F


def test_threshold_and_fraction():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert sample_threshold(0.02) == 368934881474191040
        assert sample_threshold(0.5) == 2 ** 63
        assert below(np.array([2 ** 63 - 1, 2 ** 63], dtype=np.uint64),
                     sample_threshold(0.5)).tolist() == [True, False]
        assert int(hash_sampled(PURPOSE_STREAM, 7, 0, np.arange(200000), 0.02).sum()) == 3970
        assert hash_sampled(PURPOSE_STREAM, 7, 0, np.arange(10), 1.0).all()
        # p == 1.0 selects every particle even without a seed
        assert hash_sampled(PURPOSE_STREAM, None, 0, np.arange(10), 1.0).all()
    for bad in (0.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            sample_threshold(bad)


def test_selection_is_the_same_in_shards():
    full = hash_sampled(PURPOSE_STREAM, 7, 2, np.arange(100, dtype=np.int64), 0.3)
    s0 = hash_sampled(PURPOSE_STREAM, 7, 2, np.arange(50, dtype=np.int64), 0.3)
    s1 = hash_sampled(PURPOSE_STREAM, 7, 2, 50 + np.arange(50, dtype=np.int64), 0.3)
    assert np.array_equal(full, np.concatenate([s0, s1]))
    # local indices in the second shard do not match the global slice
    assert not np.array_equal(s1, s0)
