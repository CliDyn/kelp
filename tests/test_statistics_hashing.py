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

from kelp.statistics.hashing import (PURPOSE_CLASS, PURPOSE_STREAM, PURPOSE_TRAJECTORIES,
                                     below, hash_classes, hash_sampled, particle_hash,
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


def test_class_and_trajectory_purposes():
    assert PURPOSE_CLASS == 0x6B656C705F636C73
    assert PURPOSE_TRAJECTORIES == 0x6B656C705F74726A

    def h(purpose, seed, job, pid):
        out = particle_hash(purpose, seed, job, np.array([pid], dtype=np.int64))
        assert out.dtype == np.uint64
        return int(out[0])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert h(PURPOSE_CLASS, 0, 0, 0) == 0x8EB949A656262E29
        assert h(PURPOSE_CLASS, 20261203, 0, 0) == 0x396512208BF794C9
        assert h(PURPOSE_CLASS, 20261203, 0, 1) == 0x6F13F3919062BD48
        assert h(PURPOSE_CLASS, 20261203, 3, 1) == 0xDEFD5C18160A299D
        assert h(PURPOSE_CLASS, 20261203, 0, 4999999) == 0x39953467D013128F
        assert h(PURPOSE_TRAJECTORIES, 7, 0, 0) == 0xED8DC9455CB622C7
        assert h(PURPOSE_TRAJECTORIES, 7, 3, 1) == 0x825D426E970F283B


def test_hash_classes():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        c = hash_classes(20261203, 0, np.arange(12), 8)
        assert c.dtype == np.uint8
        assert c.tolist() == [1, 0, 4, 3, 0, 1, 4, 6, 4, 4, 4, 4]
        assert hash_classes(20261203, 0, np.arange(12), 64).tolist() == [
            9, 8, 20, 27, 32, 1, 44, 22, 60, 44, 20, 4,
        ]
        n = np.bincount(hash_classes(20261203, 0, np.arange(200000), 8), minlength=8)
        assert n.min() == 24598 and n.max() == 25251


def test_classes_are_the_same_in_shards():
    full = hash_classes(20261203, 2, np.arange(100, dtype=np.int64), 8)
    s0 = hash_classes(20261203, 2, np.arange(50, dtype=np.int64), 8)
    s1 = hash_classes(20261203, 2, 50 + np.arange(50, dtype=np.int64), 8)
    assert np.array_equal(full, np.concatenate([s0, s1]))
    # local indices in the second shard do not match the global slice
    assert not np.array_equal(s1, s0)
